// Read-only smoke check for the Starlight static build. No network or third-party parser.
import { readFileSync, readdirSync } from 'node:fs';
import { posix, relative, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

const defaults = {
  handbook: fileURLToPath(new URL('../../handbook/', import.meta.url)),
  switches: fileURLToPath(new URL('../../switches.md', import.meta.url)),
  playerSettings: fileURLToPath(new URL('../../settings-for-players.md', import.meta.url)),
  dist: fileURLToPath(new URL('../dist/', import.meta.url)),
  base: '/',
};
const origin = 'https://starlight-output.invalid';
const voidElements = new Set('area base br col embed hr img input link meta param source track wbr'.split(' '));
const rawElements = new Set(['script', 'style', 'textarea', 'title', 'template']);
const entities = { amp: '&', apos: "'", gt: '>', lt: '<', nbsp: ' ', quot: '"' };

function decodeHtml(value) {
  return value.replace(/&(#x[\da-f]+|#\d+|[a-z]+);/gi, (whole, name) => {
    if (!name.startsWith('#')) {
      const key = name.toLowerCase();
      return Object.hasOwn(entities, key) ? entities[key] : whole;
    }
    const hex = name[1].toLowerCase() === 'x';
    const code = Number.parseInt(name.slice(hex ? 2 : 1), hex ? 16 : 10);
    return code > 0 && code <= 0x10ffff && !(code >= 0xd800 && code <= 0xdfff)
      ? String.fromCodePoint(code) : '\ufffd';
  });
}

// Astro emits explicitly closed HTML. Only recognize real tags, attributes, and text:
// comments, script text, and snippets rendered as &lt;...&gt; cannot supply anchors.
function parseHtml(source) {
  const root = { tag: '#root', attrs: {}, children: [] };
  const stack = [root];
  const tokens = /<!--[\s\S]*?(?:-->|$)|<![^>]*>|<(\/?)([a-z][\w:-]*)(?=[\s/>])(?:[^"'<>]|"[^"]*"|'[^']*')*>/gi;
  let previous = 0;
  let match;
  while ((match = tokens.exec(source))) {
    const parent = stack.at(-1);
    if (match.index > previous) parent.children.push(source.slice(previous, match.index));
    previous = tokens.lastIndex;
    if (!match[2]) continue;
    const tag = match[2].toLowerCase();
    if (match[1]) {
      const open = stack.map((node) => node.tag).lastIndexOf(tag);
      if (open > 0) stack.length = open;
      continue;
    }
    const attrs = Object.create(null);
    const raw = match[0].slice(1 + match[2].length, -1);
    const pairs = /([^\s=/"'<>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>]+)))?/g;
    for (const [, name, dq, sq, plain] of raw.matchAll(pairs)) {
      attrs[name.toLowerCase()] ??= decodeHtml(dq ?? sq ?? plain ?? '');
    }
    const node = { tag, attrs, children: [] };
    parent.children.push(node);
    if (rawElements.has(tag)) {
      const close = new RegExp('</' + tag + '\\s*>', 'ig');
      close.lastIndex = tokens.lastIndex;
      if (close.exec(source)) previous = tokens.lastIndex = close.lastIndex;
    } else if (!voidElements.has(tag) && !/\/\s*>$/.test(match[0])) {
      stack.push(node);
    }
  }
  if (previous < source.length) stack.at(-1).children.push(source.slice(previous));
  return root;
}

function* elements(node) {
  yield node;
  for (const child of node.children) if (typeof child !== 'string') yield* elements(child);
}

const text = (node) => node.children.map((child) =>
  typeof child === 'string' ? decodeHtml(child) : text(child)).join('');
const label = (node) => text(node.children.find((child) => child.tag === 'span') ?? node)
  .replace(/\s+/g, ' ').trim();

function* walk(parent, dir = parent) {
  for (const entry of readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
    const path = resolve(dir, entry.name);
    if (entry.isDirectory()) yield* walk(parent, path);
    if (entry.isFile()) yield [relative(parent, path).split(sep).join('/'), path];
  }
}

function* srcsetUrls(srcset) {
  let remaining = srcset;
  while (remaining) {
    remaining = remaining.replace(/^[\s,]+/, '');
    if (!remaining) return;
    const token = remaining.match(/^\S+/)[0];
    yield token.replace(/,+$/, '');
    remaining = remaining.slice(token.length);
    if (!token.endsWith(',')) {
      const next = remaining.indexOf(',');
      remaining = next < 0 ? '' : remaining.slice(next + 1);
    }
  }
}

function inspect(html) {
  const root = parseHtml(html);
  const links = [];
  const anchors = new Set();
  let sidebar;
  let prose;
  let starlight = false;
  for (const { tag, attrs, children } of elements(root)) {
    if (attrs.id) anchors.add(attrs.id);
    if (tag === 'a' && attrs.name) anchors.add(attrs.name);
    if (attrs.id === 'starlight__sidebar') sidebar = { tag, attrs, children };
    if (attrs.class?.split(/\s+/).includes('sl-markdown-content')) prose = { tag, attrs, children };
    if (tag === 'meta' && attrs.name === 'generator' && /^Starlight\b/i.test(attrs.content ?? '')) {
      starlight = true;
    }
    for (const name of ['href', 'src', 'poster', 'xlink:href']) {
      if (attrs[name] !== undefined) links.push(attrs[name]);
    }
    for (const name of ['srcset', 'imagesrcset']) {
      if (attrs[name]) links.push(...srcsetUrls(attrs[name]));
    }
    if (tag === 'object' && attrs.data) links.push(attrs.data);
  }
  return { anchors, links, sidebar, prose, starlight };
}

function sidebarLinks(node, groups = []) {
  if (node.tag === 'details') {
    const summary = node.children.find((child) => child.tag === 'summary');
    groups = [...groups, summary ? label(summary) : ''];
  }
  if (node.tag === 'a') return [{ groups, label: label(node), href: node.attrs.href }];
  return node.children.flatMap((child) => typeof child === 'string' || child.tag === 'summary'
    ? [] : sidebarLinks(child, groups));
}

function pathnameOf(file) {
  if (file === 'index.html') return '/';
  if (file.endsWith('/index.html')) return '/' + file.slice(0, -'index.html'.length);
  return '/' + file;
}

function localTarget(raw, baseUrl, prefix) {
  const value = raw.trim();
  if (/^(?:[a-z][a-z\d+.-]*:|\/\/)/i.test(value)) return null;
  const url = new URL(value, baseUrl);
  const decoded = url.pathname.split('/').map(decodeURIComponent);
  if (decoded.some((part) => /[\\/\0]/.test(part) || part === '.' || part === '..')) {
    throw new Error('invalid encoded path segment');
  }
  const route = decoded.join('/');
  if (prefix !== '/' && !route.startsWith(prefix) && route !== prefix.slice(0, -1)) {
    throw new Error('path lies outside configured site base');
  }
  return {
    path: (prefix === '/' ? route.slice(1) : route.slice(prefix.length)),
    fragment: decodeURIComponent(url.hash.slice(1)),
  };
}

function resolveTarget(target, files) {
  const { path } = target;
  if (!path || path.endsWith('/')) return files.has(path + 'index.html') ? path + 'index.html' : null;
  if (files.has(path)) return path;
  if (posix.extname(path)) return null;
  for (const candidate of [path + '/index.html', path + '.html']) {
    if (files.has(candidate)) return candidate;
  }
  return null;
}

function pageUrl(file, prefix) {
  return origin + prefix.slice(0, -1) + pathnameOf(file).split('/').map(encodeURIComponent).join('/');
}

export function verify({
  handbook = defaults.handbook, switches = defaults.switches, playerSettings = defaults.playerSettings,
  dist = defaults.dist, base = defaults.base,
} = {}) {
  const errors = [];
  const prefix = base.endsWith('/') ? base : base + '/';
  if (!/^\/(?:[\w.-]+\/)*$/.test(prefix) || prefix.split('/').some((p) => p === '.' || p === '..')) {
    throw new Error('--base must be a site path such as / or /docs/');
  }
  const files = new Map(walk(resolve(dist)));
  const pages = new Map([...files].filter(([file]) => file.endsWith('.html')).map(([file, path]) =>
    [file, inspect(readFileSync(path, 'utf8'))]));
  const generated = ['player-settings.md', 'switch-reference.md'];
  const chapters = [...walk(resolve(handbook))].map(([file]) => file)
    .filter((file) => file.endsWith('.md') && file !== 'SUMMARY.md' && !generated.includes(file));
  if (!chapters.includes('index.md')) errors.push('Handbook is missing index.md.');
  chapters.push(...generated);

  function pageFor(slug) {
    return resolveTarget({ path: slug }, pages);
  }
  for (const chapter of chapters) {
    const slug = chapter.replace(/(?:^|\/)index\.md$/, '/').replace(/^\/$/, '').replace(/\.md$/, '');
    const file = pageFor(slug);
    if (!file) errors.push('Missing rendered chapter: ' + chapter);
    else if (!pages.get(file).starlight) errors.push('Rendered chapter lacks Starlight metadata: ' + file);
  }

  let linkCount = 0;
  let fragmentCount = 0;
  for (const [file, page] of pages) {
    for (const href of new Set(page.links)) {
      const detail = file + ': ' + JSON.stringify(href);
      try {
        const target = localTarget(href, pageUrl(file, prefix), prefix);
        if (!target) continue;
        linkCount++;
        const found = resolveTarget(target, files);
        if (!found) errors.push('Missing target: ' + detail);
        else if (target.fragment && pages.has(found) && target.fragment !== 'top'
          && !target.fragment.startsWith(':~:text=')
          && !pages.get(found).anchors.has(target.fragment.split(':~:text=')[0])) {
          errors.push('Missing page fragment: ' + detail + ' (' + found + ')');
        }
        if (target.fragment && found && pages.has(found)) fragmentCount++;
      } catch (error) {
        errors.push('Invalid local link: ' + detail + ' (' + error.message + ')');
      }
    }
  }

  // Check generated content, not links from the shared sidebar to it.
  const playerFile = pageFor('player-settings');
  const referenceFile = pageFor('switch-reference');
  const player = pages.get(playerFile)?.prose;
  const reference = pages.get(referenceFile)?.prose;
  if (!player || ![...elements(player)].some((node) => {
    if (node.tag !== 'a' || !node.attrs.href) return false;
    try {
      const target = localTarget(node.attrs.href, pageUrl(playerFile, prefix), prefix);
      return target && resolveTarget(target, pages) === referenceFile;
    } catch { return false; }
  })) errors.push('Player settings prose does not link to the full switch reference.');

  function checkRows(markdown, prose, width, title) {
    const expected = [...readFileSync(markdown, 'utf8')
      .matchAll(/^\|\s*\x60(LARP_[A-Z0-9_]+)\x60\s*\|/gm)].map((match) => match[1]);
    const actual = [];
    if (prose) {
      for (const row of elements(prose)) {
        if (row.tag !== 'tr') continue;
        const cells = row.children.filter((child) => child.tag === 'td');
        const name = cells.length ? text(cells[0]).trim() : '';
        if (!/^LARP_[A-Z0-9_]+$/.test(name)) continue;
        actual.push(name);
        if (cells.length !== width) errors.push(title + ': ' + name
          + ' has ' + cells.length + ' data cells, expected ' + width + '.');
      }
    }
    if (!expected.length) errors.push(title + ': no canonical Markdown switch rows found.');
    if (new Set(expected).size !== expected.length) errors.push(title + ': duplicate canonical switch names.');
    if (new Set(actual).size !== actual.length) errors.push(title + ': duplicate rendered switch names.');
    if (expected.length !== actual.length || expected.some((name, i) => name !== actual[i])) {
      const first = expected.findIndex((name, i) => name !== actual[i]);
      const at = first < 0 ? expected.length : first;
      errors.push(title + ': rendered rows differ from canonical Markdown at row ' + (at + 1)
        + ' (expected ' + (expected[at] ?? 'end') + ', found ' + (actual[at] ?? 'end')
        + '; ' + actual.length + ' rendered, ' + expected.length + ' canonical).');
    }
    return actual.length;
  }

  const switchRows = checkRows(switches, reference, 7, 'Full switch reference');
  const playerRows = checkRows(playerSettings, player, 4, 'Player settings');

  const routes = [
    ['memory', 'Memory and residency'],
    ['host-ram', 'Host RAM and commit'],
    ['vram-residency', 'VRAM and residency'],
    ['streaming', 'Streaming'],
  ];
  const formerMemoryAnchors = [
    'is-it-memory-pressure-paging-or-gpu-residency-churn',
    'controls-not-presets',
    'vram-governor-tiers',
    'where-the-allocations-come-from',
    'evidence-that-an-allocation-policy-acted',
    'keep-mip-visibility-ordered',
    'what-the-first-native-drive-showed',
  ];
  const memory = pages.get(pageFor('memory'));
  if (memory) for (const anchor of formerMemoryAnchors) {
    if (!memory.anchors.has(anchor)) errors.push('Lost existing bookmark: /memory/#' + anchor);
  }
  const hierarchy = ['Development', 'Subsystems', 'Memory'];
  for (const [slug] of routes) {
    const file = pageFor(slug);
    if (!file) {
      errors.push('Missing Memory sidebar page: /' + slug + '/');
      continue;
    }
    const { sidebar } = pages.get(file);
    if (!sidebar) {
      errors.push('Missing Starlight sidebar: ' + file);
      continue;
    }
    const entries = sidebarLinks(sidebar);
    for (const [leaf, name] of routes) {
      if (!entries.some((entry) => {
        if (entry.label !== name || entry.groups.join('/') !== hierarchy.join('/') || !entry.href) return false;
        try {
          const target = localTarget(entry.href, pageUrl(file, prefix), prefix);
          return target && !target.fragment && resolveTarget(target, pages) === pageFor(leaf);
        } catch { return false; }
      })) {
        errors.push(file + ': missing sidebar entry ' + [...hierarchy, name].join(' > '));
      }
    }
  }
  const implementation = [
    ['developer-reference', []],
    ['command-lists-internals', ['Commands and pipelines']],
    ['submission-internals', ['Commands and pipelines']],
    ['resource-transitions-internals', ['Commands and pipelines']],
    ['descriptor-binding-internals', ['Commands and pipelines']],
    ['pipeline-internals', ['Commands and pipelines']],
    ['memory-ownership-internals', ['Memory and streaming']],
    ['streaming-internals', ['Memory and streaming']],
    ['presentation-internals', ['Presentation and diagnostics']],
    ['tracing-internals', ['Presentation and diagnostics']],
    ['shader-lowering-internals', []],
    ['runtime-lifecycle-internals', []],
    ['runtime-services-internals', []],
  ];
  function verifyGroupedRoutes(index, parentGroups, routes) {
    const indexPage = pageFor(index);
    const sidebar = pages.get(indexPage)?.sidebar;
    const entries = sidebar ? sidebarLinks(sidebar) : [];
    for (const [slug, subgroup] of routes) {
      const file = pageFor(slug);
      const groups = [...parentGroups, ...subgroup].join('/');
      if (!file || !entries.some((entry) => {
        if (entry.groups.join('/') !== groups || !entry.href) return false;
        try {
          const target = localTarget(entry.href, pageUrl(indexPage, prefix), prefix);
          return target && !target.fragment && resolveTarget(target, pages) === file;
        } catch { return false; }
      })) errors.push('Missing nested route: ' + groups + ' /' + slug + '/');
    }
  }
  verifyGroupedRoutes('developer-reference', ['Development', 'Implementation reference'], implementation);
  verifyGroupedRoutes('maintainer-field-guide', ['Contributing and reference', 'Maintainer field guide'], [
    ['maintainer-field-guide', []],
    ['change-risk-matrix', []],
    ['engineering-decisions', []],
    ['incident-hitch', ['Incident playbooks']],
    ['incident-stale-mip', ['Incident playbooks']],
    ['incident-cold-cache', ['Incident playbooks']],
  ]);
  const oracle = pages.get(pageFor('shader-oracle'));
  for (const anchor of [
    'what-the-comparisons-tell-us',
    'before-treating-a-result-as-evidence',
    'read-the-verdict-not-just-the-exit-code',
  ]) {
    if (!oracle?.anchors.has(anchor)) errors.push('Lost existing bookmark: /shader-oracle/#' + anchor);
  }
  const workflow = pageFor('shader-verification-workflow');
  const shaderSidebar = pages.get(workflow)?.sidebar;
  const shaderGroups = 'Development/Shader verification/Evidence and replay';
  if (!shaderSidebar || !sidebarLinks(shaderSidebar).some((entry) => {
    if (entry.label !== 'Verify a shader candidate' || entry.groups.join('/') !== shaderGroups || !entry.href) return false;
    try {
      const target = localTarget(entry.href, pageUrl(workflow, prefix), prefix);
      return target && !target.fragment && resolveTarget(target, pages) === workflow;
    } catch { return false; }
  })) errors.push('Missing Shader verification > Evidence and replay > Verify a shader candidate sidebar entry.');
  const benchmark = pages.get(pageFor('benchmarks'));
  const captures = pages.get(pageFor('performance-captures'));
  for (const anchor of [
    'read-a-gpu-trace-export',
    'read-an-existing-lighting-trace-export',
    'validate-one-existing-presentmon-run',
  ]) {
    if (!benchmark?.anchors.has(anchor)) errors.push('Lost existing bookmark: /benchmarks/#' + anchor);
    if (!captures?.anchors.has(anchor)) errors.push('Missing capture guide heading: /performance-captures/#' + anchor);
  }
  return { errors, chapters: chapters.length, pages: pages.size, linkCount, fragmentCount,
    switchRows, playerRows };
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  try {
    const { values } = parseArgs({ options: {
      handbook: { type: 'string' }, switches: { type: 'string' }, 'player-settings': { type: 'string' },
      dist: { type: 'string' }, base: { type: 'string' },
    } });
    const result = verify({ ...values, playerSettings: values['player-settings'] });
    if (result.errors.length) {
      for (const error of result.errors) console.error(error);
      process.exitCode = 1;
    } else {
      console.log('Verified ' + result.chapters + ' chapters, ' + result.pages
        + ' rendered pages, ' + result.linkCount + ' local links and ' + result.fragmentCount
        + ' page fragments, ' + result.switchRows + ' switch rows, ' + result.playerRows
        + ' player-setting rows, and the Memory, Implementation reference, and Maintainer field guide sidebars.');
    }
  } catch (error) {
    console.error('Cannot verify Starlight output: ' + error.message);
    process.exitCode = 1;
  }
}