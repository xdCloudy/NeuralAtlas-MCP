# Security policy

## Supported release

Report vulnerabilities in the current 0.1.x release through [private GitHub vulnerability reporting](https://github.com/xdCloudy/NeuralAtlas-MCP/security/advisories/new). Include affected versions and a concise description. Share sensitive prompts, checkpoints and credentials only through a separately agreed channel.

## Trust boundaries

The standard deployment is a single local operator and a trusted stdio client. The client can write atlas data and stage experiments. Any client with access to that stdio session can read its stored research data and request execution of an already approved plan. Filesystem ACLs on the private state directory must restrict access to the operator and the trusted server process. New state uses restrictive Unix modes. On Windows or pre-existing directories, arrange equivalent account ACLs.

An experiment approval is a local CLI action. Review its design, fingerprint and backend/device profile. The local database atomically consumes the grant after the worker acquires the execution lease and before receiving the operation. Put the approval CLI and database outside the write reach of any untrusted client or agent-side shell. A party with write access to the operator account or state can bypass this boundary.

Checkpoints and metadata are untrusted parsers' inputs. Operators choose the root and aliases. The worker confines checkpoint references to that root, invokes fixed operations, disables Hugging Face network access via offline mode, and loads only local safetensors for runtime. Remote model code, pickle weights, externally supplied hooks and arbitrary shell commands are unavailable. Use a controlled immutable model root. Filesystem path checks and change detection do not defend against an attacker who can race checkpoint replacement as the server account.

Fresh child processes provide lifecycle and temporary-state isolation. Native workers run with the server account's operating-system rights. Keep that account separate from sensitive files, or use the documented non-root, network-disabled Docker profile with read-only mounts and resource controls. The native RSS sampler, CUDA allocator limit and preflight checks are best-effort. The Docker profile supplies an independent operating-system memory limit.

SQLite data includes token IDs, excerpts from activations, experimental scores, untrusted labels, and interpretations. Back it up as sensitive research data. The operational audit stores lifecycle labels, alias or content IDs, and timestamps, without raw prompts or model paths. It is an administrative log and can be altered by someone with state-file write access. Output artefacts and atlas text can still contain externally supplied content. Render them as data when integrating with an agent. The project never writes or deploys modified checkpoints.
