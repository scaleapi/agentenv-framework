"""A tool result's embedded file reaches the model: opencode-ai 1.17.18 drops a file of any type but an image or a PDF
("Binary MCP resource omitted"), and gives a PDF only to a model that declares pdf input, so each turn reaches its MCP
servers through a loopback relay that sends a file that has text (a PDF's by pdftotext) as a text resource, which the
CLI puts in the tool result."""
import asyncio
import base64
import contextlib
import gzip
import io
import json
import shutil
import subprocess
import time
import zipfile
from urllib.parse import urljoin

import pytest
from aiohttp import ClientSession, web
from yarl import URL

from tst.unit.agents.opencode.agent import opencode_bridge

TEXT = "Invoice 42: total due 100.00\n"
# One page that reads "Invoice 42", with no xref table, which pdftotext rebuilds.
PDF = (b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
       b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 100]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
       b"4 0 obj<</Length 41>>stream\nBT /F1 12 Tf 10 50 Td (Invoice 42) Tj ET\nendstream endobj\n"
       b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\ntrailer<</Root 1 0 R>>\n%%EOF\n")


def _result(*content, id_: int = 1) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "result": {"content": [{"type": "text", "text": '{"filename": "a"}'}, *content]}}


def _blob(data: bytes, mime: str = "application/pdf") -> dict:
    return {"type": "resource", "resource": {"uri": "mail:///attachment/a1", "mimeType": mime,
                                             "blob": base64.b64encode(data).decode()}}


def _resource(message: dict) -> dict:
    return message["result"]["content"][1]["resource"]


def test_a_file_whose_bytes_are_text_becomes_a_text_resource():
    for mime in ("application/pdf", "text/plain", "text/csv"):
        message = _result(_blob(TEXT.encode(), mime))

        assert opencode_bridge._text_files(message) is True
        assert _resource(message) == {"uri": "mail:///attachment/a1", "mimeType": mime, "text": TEXT}


def test_an_image_binary_bytes_and_a_pdf_without_text_are_left_as_they_came():
    for data, mime in ((b"%PDF-1.7 bytes", "application/pdf"), (TEXT.encode(), "image/png"),
                       (b"\xff\xfe\x00bytes", "application/octet-stream")):
        message = _result(_blob(data, mime))
        before = json.dumps(message)

        assert opencode_bridge._text_files(message) is False
        assert json.dumps(message) == before


def test_a_pdf_goes_as_its_text_from_pdftotext(monkeypatch):
    seen = []

    def run(cmd, **kwargs):
        seen.append((cmd, kwargs["input"]))
        return subprocess.CompletedProcess(cmd, 0, stdout=TEXT.encode(), stderr=b"")

    monkeypatch.setattr(opencode_bridge.subprocess, "run", run)
    message = _result(_blob(PDF))

    assert opencode_bridge._text_files(message) is True
    assert _resource(message)["text"] == TEXT
    assert seen == [(["pdftotext", "-layout", "-enc", "UTF-8", "-", "-"], PDF)]


def test_a_pdf_is_left_as_it_came_when_pdftotext_is_missing_fails_or_finds_no_text(monkeypatch):
    for outcome in (FileNotFoundError("pdftotext"), subprocess.CalledProcessError(1, "pdftotext"),
                    subprocess.TimeoutExpired("pdftotext", 30), b" \n\x0c"):
        def run(cmd, outcome=outcome, **kwargs):
            if isinstance(outcome, Exception):
                raise outcome
            return subprocess.CompletedProcess(cmd, 0, stdout=outcome, stderr=b"")

        monkeypatch.setattr(opencode_bridge.subprocess, "run", run)
        message = _result(_blob(PDF))

        assert opencode_bridge._text_files(message) is False
        assert "blob" in _resource(message)


@pytest.mark.skipif(shutil.which("pdftotext") is None, reason="poppler's pdftotext isn't installed")
def test_a_real_pdf_reads_as_its_text():
    message = _result(_blob(PDF))

    assert opencode_bridge._text_files(message) is True
    assert _resource(message)["text"].strip() == "Invoice 42"


def test_a_long_text_file_is_cut_with_a_note():
    message = _result(_blob(("a" * (opencode_bridge._TOOL_FILE_TEXT_LIMIT + 5)).encode()))

    opencode_bridge._text_files(message)

    assert _resource(message)["text"].endswith("\n[5 more characters not shown]")


W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _zip(parts: dict[str, str | bytes], types: bool = True) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in ({"[Content_Types].xml": "<Types/>"} if types else {}).items() | parts.items():
            archive.writestr(name, data)
    return out.getvalue()


def _docx(body: str, styles: str = "") -> bytes:
    return _zip({"word/document.xml": f"<w:document {W}><w:body>{body}</w:body></w:document>",
                 **({"word/styles.xml": f"<w:styles {W}>{styles}</w:styles>"} if styles else {})})


def _xlsx(sheets: dict[str, str], strings: list[str] = (), target: str = "worksheets/", dimension: str = "",
          styles: str = "") -> bytes:
    """A workbook whose sheets are named in workbook.xml and found through its rels, the second listed first."""
    names = list(sheets)
    listed = "".join(f'<sheet name="{n}" sheetId="{i + 1}" r:id="rId{i + 1}"/>' for i, n in enumerate(names))
    rels = "".join(f'<Relationship Id="rId{i + 1}" Target="{target}s{i + 1}.xml"/>' for i in range(len(names)))
    shared = "".join(f"<si><t>{t}</t></si>" for t in strings)
    return _zip({
        "xl/workbook.xml": f"<workbook {S} {R}><sheets>{listed}</sheets></workbook>",
        "xl/_rels/workbook.xml.rels": f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>',
        "xl/sharedStrings.xml": f"<sst {S}>{shared}</sst>",
        **({"xl/styles.xml": f"<styleSheet {S}>{styles}</styleSheet>"} if styles else {}),
        **{f"xl/worksheets/s{i + 1}.xml": f"<worksheet {S}>{dimension}<sheetData>{sheets[n]}</sheetData></worksheet>"
           for i, n in enumerate(names)},
    })


def test_a_word_document_goes_as_the_drive_servers_markdown():
    body = ('<w:p><w:r><w:t>Invoice </w:t></w:r><w:r><w:t>42</w:t><w:tab/><w:t>due</w:t></w:r></w:p>'
            '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Item</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Cost</w:t></w:r></w:p></w:tc></w:tr>'
            '<w:tr><w:tc><w:p><w:r><w:t>Desk</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>100.00</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
            '<w:sdt><w:sdtContent><w:p><w:r><w:t>Signed</w:t><w:br/><w:t>Ann</w:t></w:r></w:p></w:sdtContent></w:sdt>')
    message = _result(_blob(_docx(body), DOCX_MIME))

    assert opencode_bridge._text_files(message) is True
    # As the server's python-docx read: a table as a pipe table set off by blank lines; a content control at the
    # body's level (w:sdt) left out.
    assert _resource(message)["text"] == "Invoice 42\tdue\n\n| Item | Cost |\n|---|---|\n| Desk | 100.00 |\n"


def test_a_word_documents_headings_lists_and_merged_cells_are_the_servers():
    styles = ('<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
              '<w:style w:type="paragraph" w:styleId="H2"><w:name w:val="heading 2"/></w:style>'
              '<w:style w:type="paragraph" w:styleId="LP"><w:name w:val="List Paragraph"/></w:style>')
    cell = lambda text, pr="": f"<w:tc>{pr}<w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:tc>"  # noqa: E731
    body = ('<w:p><w:pPr><w:pStyle w:val="H2"/></w:pPr><w:hyperlink><w:r><w:t>Fees</w:t></w:r></w:hyperlink></w:p>'
            '<w:p><w:pPr><w:pStyle w:val="LP"/></w:pPr><w:r><w:t> late fee </w:t></w:r></w:p><w:p/>'
            '<w:tbl><w:tr>' + cell("a|b", '<w:tcPr><w:vMerge w:val="restart"/></w:tcPr>') + cell("x") + '</w:tr>'
            '<w:tr>' + cell("", "<w:tcPr><w:vMerge/></w:tcPr>") + cell("y") + '</w:tr>'
            '<w:tr>' + cell("both", '<w:tcPr><w:gridSpan w:val="2"/></w:tcPr>') + '</w:tr></w:tbl>')

    assert opencode_bridge._file_text(_docx(body, styles)) == (
        "## Fees\n- late fee\n\n| a\\|b | x |\n|---|---|\n| a\\|b | y |\n| both |  |\n")


def test_a_workbook_goes_as_each_sheet_by_name_as_csv():
    totals = ('<row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="inlineStr"><is><t>Paid, net</t></is></c></row>'
              '<row r="3"><c r="A3"><v>45291</v></c><c r="B3"><f>SUM(1,2)</f><v>3</v></c><c r="C3" t="b"><v>1</v></c></row>'
              '<row r="4"><c r="A4" t="s"><v>1</v></c><c r="B4" t="e"><v>#DIV/0!</v></c></row>')
    data = _xlsx({"Totals": totals, "Empty": ""}, strings=["Date", "Note"])

    text = opencode_bridge._file_text(data)

    # As the server's openpyxl read: a formula as its cached value, a missing row as an empty line, CSV's CRLF.
    assert text == '## Sheet: Totals\nDate,,"Paid, net"\r\n\r\n45291,3,True\r\nNote,#DIV/0!\r\n## Sheet: Empty\n'


def test_a_workbooks_dates_and_dimension_are_read_as_the_server_reads_them():
    styles = ('<numFmts><numFmt numFmtId="164" formatCode="dd/mm/yyyy;@"/></numFmts>'
              '<cellXfs><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/><xf numFmtId="46"/></cellXfs>')
    row = ('<row r="2"><c r="A2" s="1"><v>45291</v></c><c r="B2" s="2"><v>45291.5</v></c>'
           '<c r="C2" s="3"><v>1.25</v></c><c r="D2" s="1"><v>0.75</v></c><c r="E2"><v>1E3</v></c></row>')
    data = _xlsx({"Dates": row}, dimension='<dimension ref="A1:F3"/>', styles=styles)

    assert opencode_bridge._file_text(data) == (
        '## Sheet: Dates\n,,,,,\r\n2023-12-31 00:00:00,2023-12-31 12:00:00,"1 day, 6:00:00",18:00:00,1000.0,\r\n')


def test_a_workbook_too_long_or_too_wide_is_cut_with_a_note(monkeypatch):
    monkeypatch.setattr(opencode_bridge, "_TOOL_FILE_TEXT_LIMIT", 60)
    monkeypatch.setattr(opencode_bridge, "_XLSX_MAX_COLUMNS", 2)
    rows = "".join(f'<row r="{i}"><c r="A{i}"><v>{i}</v></c><c r="XFD{i}"><v>9</v></c></row>' for i in range(1, 100))

    message = _result(_blob(_xlsx({"Big": rows}), XLSX_MIME))

    assert opencode_bridge._text_files(message) is True
    text = _resource(message)["text"]
    # The workbook's own note fits within the limit, so the generic cut never hides it.
    assert len(text) <= 60 and "more characters not shown" not in text
    assert text.startswith("## Sheet: Big\n1,\r\n2,\r\n") and text.endswith("\n[the rest of the workbook not shown]\n")
    assert "99" not in text and "9," not in text
    wide = '<row r="1"><c r="A1"><v>1</v></c><c r="XFD1"><v>9</v></c></row>'
    assert opencode_bridge._file_text(_xlsx({"Wide": wide})) == "## Sheet: Wide\n1,\r\n[columns past 2 not shown]\n"
    # A reference of a million letters is read only to the cap.
    long_ref = f'<row r="1"><c r="A1"><v>1</v></c><c r="{"Z" * 1_000_000}1"><v>9</v></c></row>'
    assert opencode_bridge._file_text(_xlsx({"Long": long_ref})) == "## Sheet: Long\n1,\r\n[columns past 2 not shown]\n"


def test_a_sheet_found_through_a_relative_or_rooted_target_is_read():
    for target in ("./worksheets/", "../xl/worksheets/", "/xl/worksheets/"):
        data = _xlsx({"One": '<row r="1"><c r="A1"><v>7</v></c></row>'}, target=target)

        assert opencode_bridge._file_text(data) == "## Sheet: One\n7\r\n"


def test_a_non_ascii_letter_ends_a_cell_reference():
    # "ß".upper() is "SS", two letters, so a reference takes ASCII letters alone; one without is the next cell over.
    row = '<row r="1"><c r="A1"><v>1</v></c><c r="ß1"><v>2</v></c></row>'

    assert opencode_bridge._file_text(_xlsx({"Odd": row})) == "## Sheet: Odd\n1,2\r\n"


def test_a_long_document_is_cut_at_a_line_with_its_note(monkeypatch):
    monkeypatch.setattr(opencode_bridge, "_TOOL_FILE_TEXT_LIMIT", 60)
    body = "".join(f"<w:p><w:r><w:t>line {i}</w:t></w:r></w:p>" for i in range(100))
    message = _result(_blob(_docx(body), DOCX_MIME))

    assert opencode_bridge._text_files(message) is True
    text = _resource(message)["text"]
    assert len(text) <= 60 and "more characters not shown" not in text
    assert text.startswith("line 0\nline 1\n") and text.endswith("\n[the rest of the document not shown]\n")


def test_a_first_paragraph_past_the_limit_is_cut_within_it(monkeypatch):
    monkeypatch.setattr(opencode_bridge, "_TOOL_FILE_TEXT_LIMIT", 60)

    text = opencode_bridge._file_text(_docx("<w:p><w:r><w:t>" + "a" * 500 + "</w:t></w:r></w:p>"))

    assert len(text) <= 60 and text == "a" * (60 - 37 - 1) + "\n[the rest of the document not shown]\n"


def test_a_zip_that_is_corrupt_too_big_or_not_a_document_is_left_as_it_came(monkeypatch):
    docx = _docx("<w:p><w:r><w:t>hi</w:t></w:r></w:p>")
    for data in (docx[:40], b"PK\x03\x04" + b"\x00" * 100,  # cut short, garbage
                 _zip({"word/document.xml": "<w:document"}),  # bad XML
                 _zip({"word/document.xml": '<?xml version="1.0" encoding="no-such-codec"?><x/>'}),  # unknown encoding
                 _zip({"notes.txt": "hello"}),  # a plain zip
                 _zip({"word/document.xml": "<x/>"}, types=False),  # no [Content_Types].xml
                 _docx("")):  # no text
        message = _result(_blob(data, DOCX_MIME))

        assert opencode_bridge._text_files(message) is False
        assert "blob" in _resource(message)

    # A part that unpacks past the cap (a zip bomb), and a zip of too many entries.
    monkeypatch.setattr(opencode_bridge, "_OFFICE_MAX_XML_BYTES", 1000)
    assert opencode_bridge._file_text(_docx("<w:p><w:r><w:t>" + "a" * 2000 + "</w:t></w:r></w:p>")) is None
    monkeypatch.setattr(opencode_bridge, "_OFFICE_MAX_XML_BYTES", 64 * 1024 * 1024)
    # Parts of more XML elements than the cap, which would cost far more memory than their bytes.
    monkeypatch.setattr(opencode_bridge, "_OFFICE_MAX_ELEMENTS", 50)
    assert opencode_bridge._file_text(_docx("<w:p/>" * 100)) is None
    monkeypatch.setattr(opencode_bridge, "_OFFICE_MAX_ENTRIES", 3)
    assert opencode_bridge._file_text(_zip({"word/document.xml": "<x/>", "a": "", "b": ""})) is None


def test_a_json_answer_and_a_batch_are_rewritten_and_others_left_as_they_came():
    single = json.dumps(_result(_blob(TEXT.encode()))).encode()
    batch = json.dumps([_result(_blob(TEXT.encode()), id_=1), {"jsonrpc": "2.0", "id": 2, "result": {"tools": []}}]).encode()
    other = json.dumps({"jsonrpc": "2.0", "id": 3, "result": {"tools": []}}).encode()

    assert _resource(json.loads(opencode_bridge._json_with_text_files(single)))["text"] == TEXT
    assert _resource(json.loads(opencode_bridge._json_with_text_files(batch))[0])["text"] == TEXT
    assert opencode_bridge._json_with_text_files(other) is other
    assert opencode_bridge._json_with_text_files(b"not json") == b"not json"


def test_an_event_keeps_its_other_fields_and_line_ends():
    data = json.dumps(_result(_blob(TEXT.encode())))
    for end in (b"\n", b"\r\n", b"\r"):
        event = b"event: message" + end + b"id: 7" + end + b"data: " + data.encode() + end + end

        out = opencode_bridge._sse_with_text_files(event)

        lines = out.split(end)
        assert lines[:2] == [b"event: message", b"id: 7"] and out.endswith(end + end)
        assert _resource(json.loads(lines[2].removeprefix(b"data: ")))["text"] == TEXT
    keepalive = b": ping\n\n"
    assert opencode_bridge._sse_with_text_files(keepalive) is keepalive


def test_events_end_at_a_blank_line_of_any_line_ends():
    stream = b"data: 1\n\ndata: 2\r\n\r\ndata: 3\r\rdata: 4\r\n\ndata: 5\r\r\ndata: 6\r\n"

    events, rest = opencode_bridge._sse_events(stream)

    assert events == [b"data: 1\n\n", b"data: 2\r\n\r\n", b"data: 3\r\r", b"data: 4\r\n\n", b"data: 5\r\r\n"]
    assert rest == b"data: 6\r\n"
    # A CRLF split across chunks is one line end, so the event waits for its blank line.
    assert opencode_bridge._sse_events(b"data: 7\r") == ([], b"data: 7\r")
    assert opencode_bridge._sse_events(b"data: 7\r\n\r\n") == ([b"data: 7\r\n\r\n"], b"")


def test_an_event_cut_off_at_the_end_of_its_stream_is_still_rewritten():
    out = opencode_bridge._sse_with_text_files(b"data: " + json.dumps(_result(_blob(TEXT.encode()))).encode())

    assert _resource(json.loads(out.split(b"\n")[0].removeprefix(b"data: ")))["text"] == TEXT


@pytest.mark.parametrize(("data", "named"), [
    ("/messages/?session_id=abc", "/T/0/messages/?session_id=abc"),
    ("messages?session_id=abc", "/T/0/svc/mail/messages?session_id=abc"),
    ("http://gw:8080/svc/mail/messages?session_id=abc", "/T/0/svc/mail/messages?session_id=abc"),
])
def test_an_endpoint_event_names_its_url_at_the_relay(data, named):
    event = f"event: endpoint\r\ndata: {data}\r\n\r\n".encode()

    out = opencode_bridge._sse_endpoint(event, URL("http://gw:8080/svc/mail/sse"), "/T/0")

    assert out == f"event: endpoint\r\ndata: {named}\r\n\r\n".encode()


def test_an_event_other_than_an_endpoint_is_left_as_it_came():
    event = b'event: message\ndata: {"endpoint": "/x"}\n\n'

    assert opencode_bridge._sse_endpoint(event, URL("http://gw/sse"), "/T/0") is event


@pytest.mark.usefixtures("socket_enabled")
def test_the_relay_rewrites_tool_files_and_passes_the_rest_on():
    async def scenario():
        seen = []
        message = json.dumps(_result(_blob(TEXT.encode())))

        async def upstream(request: web.Request) -> web.StreamResponse:
            seen.append((request.method, request.headers.get("Mcp-Session-Id"), await request.read()))
            if request.method == "GET":
                return web.Response(text="plain", content_type="text/plain", headers={"Mcp-Session-Id": "s1"})
            if request.query.get("as") == "json":
                return web.Response(text=message, content_type="application/json", headers={"Mcp-Session-Id": "s1"})
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Mcp-Session-Id": "s1"})
            await response.prepare(request)
            event = f"event: message\ndata: {message}\n\n".encode()
            for piece in (event[:10], event[10:-1], event[-1:] + b": ping\n\n"):  # split across chunks
                await response.write(piece)
            await response.write_eof()
            return response

        app = web.Application()
        app.router.add_route("*", "/mcp", upstream)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/mcp"
        try:
            servers = {"env": {"url": url, "headers": {"X-Role": "r"}}}
            async with opencode_bridge._tool_files_relay(servers) as relayed, ClientSession() as client:
                assert relayed["env"]["headers"] == {"X-Role": "r"} and relayed["env"]["url"] != url
                at = relayed["env"]["url"]
                async with client.post(at, data=b'{"call": 1}', headers={"Mcp-Session-Id": "s1"}) as answer:
                    streamed = await answer.read()
                    assert answer.headers["Mcp-Session-Id"] == "s1"
                async with client.post(at + "?as=json", data=b"{}") as answer:
                    as_json = await answer.read()
                async with client.get(at) as answer:
                    assert await answer.text() == "plain"
                async with client.get(at.rsplit("/", 2)[0] + "/wrong/0") as answer:
                    assert answer.status == 404
        finally:
            await runner.cleanup()
        return seen, streamed, as_json

    seen, streamed, as_json = asyncio.run(scenario())

    assert seen[0] == ("POST", "s1", b'{"call": 1}')
    event, ping = streamed.split(b"\n\n")[:2]
    assert ping == b": ping"
    assert _resource(json.loads(event.split(b"\n")[1].removeprefix(b"data: ")))["text"] == TEXT
    assert _resource(json.loads(as_json))["text"] == TEXT


@pytest.mark.usefixtures("socket_enabled")
def test_a_legacy_sse_server_takes_its_messages_through_the_relay():
    async def scenario():
        posted = []
        replies: asyncio.Queue = asyncio.Queue()

        async def stream(request: web.Request) -> web.StreamResponse:
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b"event: endpoint\ndata: /svc/messages/?session_id=abc\n\n")
            reply = await asyncio.wait_for(replies.get(), 5)
            await response.write(f"event: message\ndata: {json.dumps(reply)}\n\n".encode())
            await response.write_eof()
            return response

        async def messages(request: web.Request) -> web.Response:
            posted.append((request.query.get("session_id"), await request.read()))
            await replies.put(_result(_blob(TEXT.encode())))
            return web.Response(status=202, text="Accepted")

        app = web.Application()
        app.router.add_get("/svc/sse", stream)
        app.router.add_post("/svc/messages/", messages)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/svc/sse"
        try:
            async with opencode_bridge._tool_files_relay({"env": {"url": url}}) as relayed, ClientSession() as client:
                at = relayed["env"]["url"]
                async with client.get(at) as events:
                    assert (await events.content.readline()).strip() == b"event: endpoint"
                    endpoint = (await events.content.readline()).strip().removeprefix(b"data: ").decode()
                    await events.content.readline()
                    async with client.post(urljoin(at, endpoint), data=b'{"call": 1}') as answer:
                        assert answer.status == 202
                    lines = [await events.content.readline() for _ in range(2)]
        finally:
            await runner.cleanup()
        return at, endpoint, posted, lines

    at, endpoint, posted, lines = asyncio.run(scenario())

    assert endpoint == URL(at).path + "/svc/messages/?session_id=abc"
    assert posted == [("abc", b'{"call": 1}')]
    assert _resource(json.loads(lines[1].removeprefix(b"data: ")))["text"] == TEXT


@pytest.mark.usefixtures("socket_enabled")
def test_an_answer_that_came_compressed_goes_on_decompressed():
    async def scenario():
        message = json.dumps(_result(_blob(TEXT.encode()))).encode()

        async def upstream(request: web.Request) -> web.Response:
            body, kind = (message, "application/json") if request.method == "POST" else (b"plain", "text/plain")
            return web.Response(body=gzip.compress(body), content_type=kind, headers={"Content-Encoding": "gzip"})

        app = web.Application()
        app.router.add_route("*", "/mcp", upstream)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/mcp"
        try:
            async with opencode_bridge._tool_files_relay({"env": {"url": url}}) as relayed, \
                    ClientSession(auto_decompress=False) as client:
                async with client.post(relayed["env"]["url"], data=b"{}") as answer:
                    as_json = (answer.headers.get("Content-Encoding"), await answer.read())
                async with client.get(relayed["env"]["url"]) as answer:
                    plain = (answer.headers.get("Content-Encoding"), await answer.read())
        finally:
            await runner.cleanup()
        return as_json, plain

    (json_encoding, as_json), plain = asyncio.run(scenario())

    assert json_encoding is None and _resource(json.loads(as_json))["text"] == TEXT
    assert plain == (None, b"plain")


@pytest.mark.usefixtures("socket_enabled")
def test_the_relay_closes_at_once_with_a_stream_the_cli_left_open():
    async def scenario():
        async def silent(request: web.Request) -> web.StreamResponse:
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await asyncio.sleep(3600)
            return response

        app = web.Application()
        app.router.add_get("/mcp", silent)
        runner = web.AppRunner(app, handler_cancellation=True)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/mcp"
        try:
            async with contextlib.AsyncExitStack() as stack, ClientSession() as client:
                relayed = await stack.enter_async_context(opencode_bridge._tool_files_relay({"env": {"url": url}}))
                async with client.get(relayed["env"]["url"]) as stream:
                    assert stream.status == 200
                    stream.close()
                started = time.monotonic()
                await stack.aclose()
                return time.monotonic() - started
        finally:
            await runner.cleanup()

    assert asyncio.run(scenario()) < 5


@pytest.mark.usefixtures("socket_enabled")
def test_every_turn_gives_the_cli_its_mcp_servers_through_the_relay(monkeypatch):
    seen = {}

    @contextlib.asynccontextmanager
    async def relay(upstream, calls, **options):
        yield "http://relay"

    async def turn(prompt, context_id, **kwargs):
        seen.update(kwargs)
        return opencode_bridge.OpencodeResult(response="", tool_call_count=0, session_id=None)

    monkeypatch.setattr(opencode_bridge, "model_relay", relay)
    monkeypatch.setattr(opencode_bridge, "_run_opencode", turn)

    asyncio.run(opencode_bridge.run_opencode("go", "ctx", web_tools=True, mcp_servers={"env": {"url": "http://gw:1/mcp"}}))

    assert seen["mcp_servers"]["env"]["url"].startswith("http://127.0.0.1:")


def test_a_row_numbered_far_past_the_last_or_beyond_a_float_is_bounded(monkeypatch):
    monkeypatch.setattr(opencode_bridge, "_TOOL_FILE_TEXT_LIMIT", 60)
    far = '<row r="1"><c r="A1"><v>1</v></c></row><row r="1000000000000"><c r="A1000000000000"><v>2</v></c></row>'

    text = opencode_bridge._file_text(_xlsx({"Sparse": far}))

    assert len(text) <= 60 and text.endswith("\n[the rest of the workbook not shown]\n")
    # r="1e400" is infinity as a float: the row after the previous one, as a row without r.
    assert opencode_bridge._file_text(_xlsx({"Odd": '<row r="1e400"><c><v>3</v></c></row>'})) == "## Sheet: Odd\n3\r\n"


def test_a_row_of_long_repeated_strings_stops_at_the_limit(monkeypatch):
    monkeypatch.setattr(opencode_bridge, "_TOOL_FILE_TEXT_LIMIT", 60)
    row = '<row r="1">' + "".join(f'<c r="{c}1" t="s"><v>0</v></c>' for c in "ABCDEFGH") + "</row>"

    text = opencode_bridge._file_text(_xlsx({"Long": row}, strings=["x" * 1000]))

    assert len(text) <= 60 and text.endswith("\n[the rest of the workbook not shown]\n")


def test_a_merged_cell_repeated_down_a_long_table_stops_at_the_limit(monkeypatch):
    monkeypatch.setattr(opencode_bridge, "_TOOL_FILE_TEXT_LIMIT", 60)
    first = '<w:tr><w:tc><w:tcPr><w:vMerge w:val="restart"/></w:tcPr><w:p><w:r><w:t>' + "m" * 1000 + "</w:t></w:r></w:p></w:tc></w:tr>"
    rest = '<w:tr><w:tc><w:tcPr><w:vMerge/></w:tcPr><w:p/></w:tc></w:tr>' * 10_000

    text = opencode_bridge._file_text(_docx(f"<w:tbl>{first}{rest}</w:tbl>"))

    assert len(text) <= 60 and text.endswith("\n[the rest of the document not shown]\n")
