// Run with Bun. See README for the pinned sparkDash source and canvas package.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { createCanvas } from './.state/node_modules/@napi-rs/canvas/index.js'
const root = resolve(process.env.SPARKDASH_SRC || '../sparkDash')
const cards = await import(join(root, 'src/components/SparkPage/benchShareCard.ts'))
const s = cards.SHARE_CARD_SCALE
const src = {
  sparkName: '1 × NVIDIA L40S',
  engine: 'vllm',
  modelId: 'Muse Glimmer 1.5 30B NVFP4',
  remoteHost: 'DFlash · BF16 KV',
  labels: {
    ...cards.DEFAULT_SHARE_CARD_LABELS,
    decodeLegend: 'Aggregate measures all streams together. Stream shows the mean rate per request. TTFT is time to first token.',
    prefillLegend: 'Rate uses uncached tokens and time to first token (TTFT), adjusted for request overhead. Median sample by rate.',
  },
}
const builds = {
  decode: job => cards.buildDecodeShareCard(job, src, job.completedAt),
  prose: job => cards.buildDecodeShareCard(job, src, job.completedAt),
  prefill: job => cards.buildPrefillShareCard(job, src, job.completedAt),
  quality: job => {
    const card = cards.buildQualityShareCard(job, null, src, job.completedAt)
    const categories = Object.values(job.results.categories)
    const count = key => categories.reduce((n, x) => n + x[key], 0)
    const [low, high] = job.results.overallCi
    card.quality.runLabel = 'Concurrency ' + job.config.concurrency + ' · 95% CI ' + low + '–' + high + '%'
    card.legend = 'Mean of category scores. ' + count('passed') + ' correct across ' + count('total') +
      ' prompts · ' + (count('total') - count('scored')) + ' unscored · ' + count('errors') + ' request errors.'
    return card
  },
}
const args = process.argv.slice(2).filter(arg => arg !== '--saved')
const only = args[0]
if (args.length > 1 || (only && !Object.hasOwn(builds, only))) {
  throw Error('Usage: bun render.mjs [--saved] [decode|prose|prefill|quality]')
}
const saved = process.argv.includes('--saved')
const summary = saved ? JSON.parse(readFileSync('results/summary.json')) : {}
const images = new Map()
for (const [name, build] of Object.entries(builds)) {
  if (only && name !== only) continue
  if (!saved) summary[name] = JSON.parse(readFileSync('.state/' + name + '.json'))
  const job = summary[name]
  if (job.status !== 'completed' || job.config.modelId !== 'meta-models/Muse-Glimmer-1.5-30B') {
    throw Error('Expected a completed Muse run')
  }
  const card = build(job)
  const canvas = createCanvas(cards.SHARE_CARD_WIDTH * s, cards.shareCardHeight(card) * s)
  const ctx = canvas.getContext('2d')
  ctx.scale(s, s)
  cards.paintShareCard(ctx, card, 'dark')
  images.set(name, canvas.toBuffer('image/png'))
}
mkdirSync('results', { recursive: true })
for (const [name, png] of images) writeFileSync('results/' + name + '.png', png)
if (!saved && !only) writeFileSync('results/summary.json', JSON.stringify(summary, null, 2) + '\n')
