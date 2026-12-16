FROM mirror.gcr.io/library/python:3.12-slim@sha256:423ed6ab25b1921a477529254bfeeabf5855151dc2c3141699a1bfc852199fbf
WORKDIR /app
COPY agentenv-protocol/ ./agentenv-protocol/
RUN pip install --no-cache-dir --timeout 60 --retries 10 './agentenv-protocol[agent]' 'websockets>=13' && useradd --create-home agent
COPY agent.py .
USER agent
CMD ["python", "agent.py"]
