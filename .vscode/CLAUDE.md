# .vscode

- `tasks.json`: `Build` (`cargo build`, the default build task) and `Test` (`cargo test`).
- `launch.json`: "Rust Launch" runs the debug binary `target/debug/gravity` with the `lldb` debugger type, which needs the CodeLLDB extension.
- Its `preLaunchTask` must match the `Build` label exactly. Renaming that task breaks the launch.
