import { accessSync, constants, existsSync, statSync } from "node:fs";
import { resolve } from "node:path";

/**
 * Find a build tool.
 *
 * `variable` names an environment variable that replaces the default tool. A
 * value without a slash is looked up on the PATH. Any other value is a path,
 * relative to the directory in which the command was started. The result is
 * null only if the variable is not set and the default tool is not on the PATH.
 */
export function toolPath(
  variable: string,
  defaultName: string,
  env: Record<string, string | undefined> = process.env,
): string | null {
  const setting = env[variable];
  const PATH = env.PATH ?? "";
  if (!setting) return Bun.which(defaultName, { PATH });
  if (!setting.includes("/")) {
    const found = Bun.which(setting, { PATH });
    if (!found) throw new Error(`${variable}: ${setting} is not on the PATH`);
    return found;
  }
  const path = resolve(setting);
  if (!existsSync(path)) {
    throw new Error(`${variable} does not exist: ${path}`);
  }
  if (!statSync(path).isFile() || !isExecutable(path)) {
    throw new Error(`${variable} is not a program: ${path}`);
  }
  return path;
}

function isExecutable(path: string): boolean {
  try {
    accessSync(path, constants.X_OK);
    return true;
  } catch {
    return false;
  }
}
