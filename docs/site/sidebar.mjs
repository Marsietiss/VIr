// Groups are for navigation only. Keep chapter slugs flat during the migration.
export const sidebar = [
  { label: 'Start here', link: '/' },
  {
    label: 'Getting started',
    items: [
      { slug: 'quickstart' },
      { slug: 'compatibility' },
      { slug: 'troubleshooting' },
      { slug: 'controls-and-input' },
      { slug: 'audio' },
    ],
  },
  {
    label: 'Settings and updates',
    items: [
      { slug: 'player-settings' },
      { slug: 'settings-notes' },
      { slug: 'image-reconstruction' },
      { slug: 'releases' },
    ],
  },
  {
    label: 'Development',
    items: [
      { slug: 'architecture' },
      {
        label: 'Subsystems',
        items: [
          {
            label: 'Runtime and platform',
            items: [
              { slug: 'xgdk' },
              { slug: 'runtime-services' },
              { slug: 'formats-and-preparation' },
            ],
          },
          {
            label: 'Rendering',
            items: [
              { slug: 'frame-walk' },
              { slug: 'renderer-objects' },
              { slug: 'ray-tracing-lighting' },
              { slug: 'renderer-defaults' },
            ],
          },
          {
            label: 'Memory',
            items: [
              { label: 'Memory and residency', slug: 'memory' },
              { label: 'Host RAM and commit', slug: 'host-ram' },
              { label: 'VRAM and residency', slug: 'vram-residency' },
              { label: 'Streaming', slug: 'streaming' },
            ],
          },
        ],
      },
      {
        label: 'Implementation reference',
        items: [
          { slug: 'developer-reference' },
          {
            label: 'Commands and pipelines',
            items: [
              { slug: 'command-lists-internals' },
              { slug: 'submission-internals' },
              { slug: 'resource-transitions-internals' },
              { slug: 'descriptor-binding-internals' },
              { slug: 'pipeline-internals' },
            ],
          },
          {
            label: 'Memory and streaming',
            items: [
              { slug: 'memory-ownership-internals' },
              { slug: 'streaming-internals' },
            ],
          },
          {
            label: 'Presentation and diagnostics',
            items: [
              { slug: 'presentation-internals' },
              { slug: 'tracing-internals' },
            ],
          },
          { slug: 'shader-lowering-internals' },
          { slug: 'runtime-lifecycle-internals' },
          { slug: 'runtime-services-internals' },
        ],
      },
      {
        label: 'Shader verification',
        collapsed: true,
        items: [
          {
            label: 'Translation and candidates',
            items: [
              { slug: 'shader-translation' },
              { slug: 'native-shaders' },
              { slug: 'static-recompilation' },
            ],
          },
          {
            label: 'Evidence and replay',
            items: [
              { slug: 'shader-oracle' },
              { slug: 'shader-verification-workflow' },
              { slug: 'rdna2-model' },
            ],
          },
        ],
      },
      {
        label: 'Performance and diagnostics',
        collapsed: true,
        items: [
          { slug: 'benchmarks' },
          { slug: 'performance-captures' },
          { slug: 'frame-pacing' },
          { slug: 'history-and-results' },
          { slug: 'control-port' },
          { slug: 'switches' },
          { label: 'Full switch reference', slug: 'switch-reference' },
        ],
      },
    ],
  },
  {
    label: 'Contributing and reference',
    items: [
      { slug: 'working-on-vir' },
      {
        label: 'Maintainer field guide',
        items: [
          { slug: 'maintainer-field-guide' },
          { slug: 'change-risk-matrix' },
          { slug: 'engineering-decisions' },
          {
            label: 'Incident playbooks',
            items: [
              { slug: 'incident-hitch' },
              { slug: 'incident-stale-mip' },
              { slug: 'incident-cold-cache' },
            ],
          },
        ],
      },
      { slug: 'maintaining' },
      { slug: 'coverage' },
      { slug: 'glossary' },
    ],
  },
];

export default sidebar;
