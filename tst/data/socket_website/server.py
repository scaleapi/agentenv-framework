"""A website on WebsiteEnvironment whose mounted app answers a WebSocket, for integration-testing that a site installed
with the protocol's website extra serves a page's WebSocket through the gateway's site route: it sends its opening
messages on connect and answers each ping with a pong."""
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from agentenv_protocol import environment_card
from agentenv_protocol.website import WebsiteEnvironment, website

OPENING = ["hello", "unread:2"]


async def socket(websocket: WebSocket) -> None:
    await websocket.accept()
    for message in OPENING:
        await websocket.send_text(message)
    try:
        while True:
            if await websocket.receive_text() == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        pass


@environment_card(name="sockets")
@website(builtin_routes=False)
class Sockets(WebsiteEnvironment):
    app = Starlette(routes=[WebSocketRoute("/socket", socket)])


if __name__ == "__main__":
    Sockets().serve()
