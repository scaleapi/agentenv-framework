"""A live site for integration tests: github.com, whose pages its server serves none of. Its data plane reads a public
repository's README from raw.githubusercontent.com and keeps what a task loads; its session is a test cookie, which
GitHub ignores. It's ready when github.com answers. Not api.github.com, which allows an unauthenticated caller 60 calls
an hour, which CI's shared addresses spend."""
import urllib.request
from typing import Optional

from pydantic import BaseModel

from agentenv_protocol import DataPart, add_data, get_data, reset_data
from agentenv_protocol.website import WebsiteEnvironment, ready_check, session_state, website


@website(domains=["github.com"], live=True,
         allow_hosts=["*.github.com", "*.githubassets.com", "*.githubusercontent.com"])
class GitHub(WebsiteEnvironment):
    class Settings(BaseModel):
        repository: str = "octocat/Hello-World"
        branch: str = "master"

    def __init__(self) -> None:
        super().__init__()
        self.loaded: list = []
        self._readme: Optional[str] = None

    def readme(self) -> str:
        """The repository's README as GitHub serves its raw files, read once."""
        if self._readme is None:
            url = f"https://raw.githubusercontent.com/{self.settings.repository}/{self.settings.branch}/README"
            with urllib.request.urlopen(url, timeout=10) as response:
                self._readme = response.read().decode()
        return self._readme

    @ready_check
    def site_answers(self) -> bool:
        with urllib.request.urlopen(urllib.request.Request("https://github.com/", method="HEAD"), timeout=10) as response:
            return response.status == 200

    @session_state
    def account(self, user: Optional[str]) -> dict:
        return {"cookies": [{"name": "agentenv_test_session", "value": user or "", "path": "/", "max_age": 600}],
                "local_storage": []}

    @reset_data
    async def _reset(self) -> None:
        self.loaded.clear()

    @add_data
    async def _add(self, parts: list) -> None:
        self.loaded.extend(part.data for part in parts if part.kind == "data")

    @get_data
    async def _state(self) -> list:
        return [DataPart(data={"repository": self.settings.repository, "readme": self.readme(), "loaded": self.loaded})]


if __name__ == "__main__":
    GitHub().serve()
