# Object stores

## Implementing `signed_fetch_url`

`load_artifact` asks the configured store for a URL to download in place of each URL a task names. It passes the
URL as written, whatever its scheme, so return None for a scheme the store does not sign.

- **Who asks.** A task author or a run's `urls` override chooses the URL, and the store signs with its own identity
  without knowing who that is. Sign only what every task author may read. `task_instance_id` is the run asking,
  when there is one, to record with the signature; it is the only caller identity the hook carries. Later context
  arrives as further keyword arguments with defaults.
- **Where the signature goes.** Carry it in the URL's query. The step keeps the query out of its own logs, the errors
  it raises and the run record, and out of what the `httpx` and local Docker sandbox loggers write during the
  download. A signature in the path, or a sandbox that logs the URL on another logger, is not covered.
- **Who fetches it.** Some sandboxes download from the agent-env process and others run curl inside the sandbox
  or on its VM host. The signed URL must be reachable from both, through the sandbox's egress rules.
- **How long it lasts.** The URL must stay valid for as long as a download and its retries take.
- **Threads and time.** The step calls the method from several threads at once and waits for it, so bound the call
  and retry inside as the store needs. The step does not retry it.
- **Failure.** When the method raises, or the URL it returns does not download, the step fetches the URL as written
  once. A failure anywhere in a sandbox's own download call counts, also a copy that call makes after the download.
  The sandbox spends its own retries on the signed URL first, so a signed URL that cannot load delays the load by
  that long.

## Permissions for uploads in parts on S3

`snapshot_env` hands a service whose card lists `http-put-parts` a multipart upload to fill. `s3:PutObject`
covers starting and completing one, and the part URLs. The credentials agent-env runs with also need, on
`<artifact key prefix>agentenv-snapshots/*`:

- `s3:ListMultipartUploadParts`, to check what was sent. Without it the step falls back to its other exports.
- `s3:AbortMultipartUpload`, to discard an upload that is not completed. Without it each one stays in the bucket,
  including the empty one a refused listing leaves.

Grant both before a service lists `http-put-parts`; when the bucket is in another account, its bucket policy must
allow them too. A process killed midway cannot abort, so also give the bucket a lifecycle rule with
`AbortIncompleteMultipartUpload`.
