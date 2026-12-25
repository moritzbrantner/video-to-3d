/** The native command line of this checkout, built on first use. */
import { join } from "node:path";
import { repository } from "../settings";

/** Its arguments follow; the program prints one JSON document, also when it fails. */
export const cliCommand = (...args: string[]) => ["cargo", "run", "--quiet", "--release",
  "--manifest-path", join(repository, "Cargo.toml"), "-p", "video-to-3d-cli", "--", ...args];

/** Run a command that writes its document to `report`, and throw the error it reports. */
export async function runCli(args: string[], report: string, environment: Record<string, string>, failure: string) {
  const child = Bun.spawn(cliCommand(...args), {
    env: { ...process.env, ...environment }, stdout: Bun.file(report), stderr: "inherit",
  });
  if (await child.exited !== 0) {
    const document = await Bun.file(report).text();
    throw new Error(document ? JSON.parse(document).error : failure);
  }
}
