import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const [command] = process.argv.slice(2);
if (process.argv.length !== 3 || !['dev', 'build', 'preview'].includes(command)) {
  throw new Error('Expected dev, build, or preview.');
}
const cli = fileURLToPath(new URL('../node_modules/astro/bin/astro.mjs', import.meta.url));
const args = [cli, command];
if (command !== 'build') args.push('--host', '127.0.0.1');
const child = spawn(process.execPath, args, {
  stdio: 'inherit',
  env: { ...process.env, ASTRO_TELEMETRY_DISABLED: '1' },
});
child.on('error', (error) => {
  console.error(error.message);
  process.exitCode = 1;
});
child.on('exit', (code) => {
  process.exitCode = code ?? 1;
});
