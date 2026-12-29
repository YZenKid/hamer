import { Plugin } from "@opencode/plugin";
import { spawn } from "node:child_process";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const runHook = (python, hookPath, cwd, prompt) =>
  new Promise((resolvePromise, rejectPromise) => {
    const child = spawn(
      python,
      [hookPath, "--host", "opencode", "--cwd", cwd],
      { cwd, stdio: ["pipe", "pipe", "ignore"] },
    );
    let stdout = "";
    let timedOut = false;
    const timeout = setTimeout(() => {
      timedOut = true;
      child.kill("SIGKILL");
    }, 2000);
    child.stdout.setEncoding("utf8");
    child.stdout.on("data", (chunk) => {
      stdout += chunk;
      if (stdout.length > 32768) child.kill("SIGKILL");
    });
    child.on("error", (error) => {
      clearTimeout(timeout);
      rejectPromise(error);
    });
    child.on("close", (code) => {
      clearTimeout(timeout);
      if (timedOut) return rejectPromise(new Error("memory hook timed out"));
      if (code !== 0) return rejectPromise(new Error("memory hook failed"));
      resolvePromise(stdout.trim());
    });
    child.stdin.end(JSON.stringify({ prompt }));
  });

const hookPath =
  process.env.BAM_HOOK_PATH ||
  join(dirname(fileURLToPath(import.meta.url)), "auto_recall.py");

export default Plugin.define({
  id: "hamer",
  async setup(ctx) {
    await ctx.session.hook("prompt", async (event) => {
      try {
        await ctx.session.instructions.entry.remove({
          sessionID: event.sessionID,
          key: "blood-memory-context",
        });
        const session = await ctx.session.get({ sessionID: event.sessionID });
        const cwd = resolve(
          session.location?.directory || ctx.location.directory,
          session.subpath || ".",
        );
        const context = await runHook(
          process.env.BAM_PYTHON || "python3",
          hookPath,
          cwd,
          event.prompt,
        );
        if (context) {
          await ctx.session.instructions.entry.put({
            sessionID: event.sessionID,
            key: "blood-memory-context",
            value: context,
          });
        }
      } catch {
        return;
      }
    });
  },
});
