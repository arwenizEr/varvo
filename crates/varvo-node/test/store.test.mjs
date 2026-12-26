// The Node binding against real stores: node --test test/
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { cpSync, mkdtempSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { randomBytes } from 'node:crypto'
import varvo from '../index.js'

const { Store } = varvo
const folder = () => join(mkdtempSync(join(tmpdir(), 'varvo-node-')), 's')
const e = (i) => [Math.cos(i * 0.37), Math.sin(i * 0.37), (i % 5) * 0.3, 0.2]

function holding(dir, needle) {
  const hits = []
  for (const f of readdirSync(dir, { recursive: true })) {
    const p = join(dir, f)
    if (statSync(p).isFile() && readFileSync(p).includes(needle)) hits.push(f)
  }
  return hits
}

test('write, recall, read back, delete and sleep', async () => {
  const path = folder()
  const s = Store.create(path, 'test-model', 4)
  const ids = s.writeMany(Array.from({ length: 30 }, (_, i) => `note ${i}`), Array.from({ length: 30 }, (_, i) => e(i)))
  assert.equal(ids.length, 30)
  const id = s.write('Maya lives in Lisbon', e(7), { keep: ['Lisbon'], entities: ['Maya'], source: 'user' })
  s.flush()
  assert.deepEqual(s.current(id), { text: 'Maya lives in Lisbon', level: 0, trust: 3 })
  const hits = s.recall('where does Maya live', e(7), 3)
  assert.equal(hits[0].id, id)
  assert.equal(hits[0].text, 'Maya lives in Lisbon')
  assert.ok(hits[0].similarity > 0.99)
  assert.throws(() => s.write('x', e(1), { source: 'nobody' }), /source is one of/)
  assert.throws(() => s.current('not hex'), /hex id/)
  s.delete(id)
  assert.equal(s.current(id), null)
  const r = await s.sleep()
  assert.equal(r.purged, 1)
  assert.equal(s.stats().memories, 30)
  assert.ok(s.isOwner())
  s.close()
  assert.equal(holding(path, 'Maya lives in Lisbon').length, 0, 'purged from every file')
  assert.throws(() => s.recall('x', e(1)), /closed/)
  const again = Store.open(path)
  assert.equal(again.stats().memories, 30)
  again.close()
})

test('an encrypted store holds no plain text and opens only with its key', () => {
  const path = folder()
  const s = Store.create(path, 'test-model', 4, { passphrase: 'node phrase' })
  s.write('the locker code is kw7203', e(2))
  s.close()
  assert.equal(holding(path, 'kw7203').length, 0)
  assert.throws(() => Store.open(path), /KeyNeeded/)
  assert.throws(() => Store.open(path, { passphrase: 'wrong' }), /WrongKey/)
  const key = randomBytes(32)
  Store.changeKey(path, { passphrase: 'node phrase' }, { key, keyId: 'test-key' })
  assert.throws(() => Store.open(path, { passphrase: 'node phrase' }), /WrongKey/)
  const g = Store.join(path, { key })
  assert.equal(g.recall('locker code', e(2), 1)[0].text, 'the locker code is kw7203')
  g.close()
  assert.throws(() => Store.open(path, { key: Buffer.alloc(5) }), /32 bytes/)
})

test('a plain store is copied into an encrypted one', () => {
  const plain = folder()
  const p = Store.create(plain, 'test-model', 4)
  p.write('plain note qn4410', e(3))
  p.close()
  const sealed = folder()
  assert.equal(Store.encryptInto(plain, sealed, { passphrase: 'copy' }).memories, 1)
  assert.equal(holding(sealed, 'qn4410').length, 0)
  const s = Store.open(sealed, { passphrase: 'copy' })
  assert.equal(s.recall('plain', e(3), 1)[0].text, 'plain note qn4410')
  s.close()
})

test('search with filters, state, context, replay, the brief and a snapshot', () => {
  const path = folder()
  const s = Store.create(path, 'test-model', 4)
  const user = s.write('the user prefers green tea', e(1), { sessionNo: 4, entities: ['tea'], scope: 'tea' })
  const web = s.write('a page says green tea is bitter', e(1), { trust: 0, source: 'web', provenance: '{"url":"x"}', entities: ['tea'] })
  const pin = s.write('always answer in English', e(2), { memoryClass: 'pinned' })
  s.flush()
  const all = s.search('green tea', e(1), { k: 5 })
  assert.ok(all.some((h) => h.id === web && h.source === 'web' && h.provenance === '{"url":"x"}'))
  const trusted = s.search('green tea', e(1), { k: 5, minTrust: 3 })
  assert.ok(trusted.every((h) => h.trust === 3) && trusted.some((h) => h.id === user))
  assert.throws(() => s.search('x', e(1), { sources: ['nowhere'] }), /source is one of/)
  assert.ok(s.related(user).some((r) => r.id === web), 'linked by the shared entity')

  assert.equal(s.getState('step'), null)
  const v1 = s.putState('step', 'planning', e(3))
  assert.deepEqual(s.getState('step'), { value: 'planning', version: v1 })
  const v2 = s.putState('step', 'booking', e(3), v1)
  assert.throws(() => s.putState('step', 'late', e(3), v1), /Stale/)
  assert.equal(s.getState('step').version, v2)

  const c = s.assembleContext('what should I drink', e(1), 500)
  assert.ok(c.stable.includes('always answer in English') && c.fresh.length === c.forms.length)
  assert.deepEqual(s.replay(4).map((m) => m.id), [user])
  const sources = s.briefSources('tea')
  assert.deepEqual(sources.map((x) => x.id), [user])
  assert.throws(() => s.briefPut('tea', 'x', e(1), []), /BadInput/)
  const b = s.briefPut('tea', 'The user likes green tea.', e(1), sources.map((x) => x.id))
  assert.equal(s.brief('tea').id, b)
  assert.equal(s.brief('tea').stale, false)
  assert.equal(s.embeddingFor('the user prefers green tea').length, 4)
  assert.equal(s.cacheGet('weather', '{}'), null)
  const snap = folder()
  assert.ok(s.snapshot(snap).files > 0)
  s.close()
  const copy = Store.open(snap)
  assert.equal(copy.current(pin).text, 'always answer in English')
  copy.close()
})

test('rewrite on surprise with a JS judge, fading with a JS summarizer, focus, the tool cache, the meter', () => {
  const path = folder()
  let s = Store.create(path, 'test-model', 4)
  s.close()
  Store.setSetting(path, 'cache.tools.weather', '{"version": "1", "ttl_seconds": 3600}')
  Store.setSetting(path, 'helper_model.min_tokens', '0')
  s = Store.open(path)
  const id = s.write('Maya lives in Lisbon near the river', [0, 1, 0, 0], { keep: ['Lisbon'] })
  s.flush()
  // a less trusted contradiction is only noted; the user's own update rewrites
  assert.equal(s.rewriteOnSurprise(id, 'Maya lives in Madrid', [0.6, 0.8, 0, 0], () => 'contradicts', { trust: 0, source: 'web', provenance: '{"url":"x"}' }), 'conflict_noted')
  assert.equal(s.rewriteOnSurprise(id, 'Maya moved from Lisbon to Porto', [0.8, 0.6, 0, 0], () => 'contradicts'), 'rewritten')
  assert.equal(s.current(id).text, 'Maya moved from Lisbon to Porto')
  assert.equal(s.rewriteOnSurprise(id, 'something else', [0, 0, 1, 0], () => { throw new Error('judge failed') }), 'noted', 'a failing judge overwrites nothing')
  // fading through the JS summarizer
  s.advanceAgentClock(60 * 3600)
  const asked = []
  const r = s.sleepWith((text, level, keep) => { asked.push(level); return 'Maya now lives in Porto' })
  assert.ok(asked.length > 0 && r.faded >= 1, JSON.stringify(r))
  assert.equal(s.current(id).text, 'Maya now lives in Porto')
  assert.equal(s.recallDetail(id).text, 'Maya moved from Lisbon to Porto', 'the full version, from the archive')
  // focus
  s.focusPin(id)
  assert.ok(s.focus().includes(id))
  s.focusRemove(id)
  assert.ok(!s.focus().includes(id))
  // the tool cache
  assert.equal(s.toolGet('weather', '{"city":"Paris"}'), null)
  const t = s.toolPut('weather', '{"city":"Paris"}', 'sunny, 21 C', [1, 0, 0, 0], { tags: ['paris'] })
  assert.deepEqual(s.toolGet('weather', '{"city":"Paris"}'), { text: 'sunny, 21 C', id: t })
  assert.equal(s.toolInvalidate('paris'), 1)
  assert.equal(s.toolGet('weather', '{"city":"Paris"}'), null)
  // the meter counted the hit and the misses
  const m = s.meter()
  assert.ok(Object.keys(m.counters).length > 0 && Array.isArray(m.tokenizers), JSON.stringify(m))
  const text = s.metrics()
  assert.ok(text.includes('# TYPE varvo_recall_seconds histogram') && /^varvo_memories \d+$/m.test(text), text)
  s.close()
})

test('sleep with an async summarizer: the event loop runs while it is asked', async () => {
  const path = folder()
  let s = Store.create(path, 'test-model', 4)
  s.close()
  Store.setSetting(path, 'helper_model.min_tokens', '0')
  s = Store.open(path)
  const a = s.write('The quarterly review moved from Monday the third to Thursday the sixth at ten', [0, 1, 0, 0], { keep: ['Thursday'] })
  const b = s.write('The office plant needs water twice a week in summer and once in winter', [1, 0, 0, 0])
  s.flush()
  s.advanceAgentClock(60 * 3600)
  let ticks = 0
  const timer = setInterval(() => ticks++, 1)
  const r = await s.sleep(async (text, level, keep) => {
    await new Promise((done) => setTimeout(done, 20)) // as a model's network call would
    return text.startsWith('The quarterly') ? 'Review: Thursday the sixth' : 'Water the plant weekly'
  })
  clearInterval(timer)
  assert.ok(r.faded >= 2, JSON.stringify(r))
  assert.ok(ticks > 0, 'the event loop ran during the sleep')
  assert.equal(s.current(a).text, 'Review: Thursday the sixth')
  assert.equal(s.current(b).text, 'Water the plant weekly')
  // a summarizer that answers at once, or fails, works the same way
  const c = s.write('A third memory that will fade in its turn after many hours pass', [0, 0, 1, 0])
  s.flush()
  s.advanceAgentClock(60 * 3600)
  await s.sleep(() => { throw new Error('model down') })
  assert.ok(s.current(c).level > 0, 'a failing summarizer falls back to truncation')
  s.close()
})

test('archive files offloaded to a cold folder are read back, then fetched home', async () => {
  const path = folder()
  Store.create(path, 'test-model', 4).close()
  Store.setSetting(path, 'archive.file_mb', '0') // a file per archiving sleep
  const s = Store.open(path)
  const a = s.write('the old code is kp30', [1, 0, 0, 0])
  const b = s.write('an old place', [0, 1, 0, 0])
  s.flush()
  assert.equal(s.rewriteOnSurprise(a, 'the code changed', [0, 0, 1, 0], () => 'contradicts'), 'rewritten')
  await s.sleep()
  assert.equal(s.rewriteOnSurprise(b, 'a new place', [0, 0, 0, 1], () => 'contradicts'), 'rewritten')
  await s.sleep()
  const far = join(mkdtempSync(join(tmpdir(), 'varvo-node-')), 'far')
  s.setColdArchive(far)
  assert.equal(s.offloadArchive().files, 1)
  assert.ok(readdirSync(join(path, 'archive')).includes('a00000001.cold'))
  assert.equal(s.recallDetail(a).text, 'the old code is kp30', 'read through the stub')
  assert.equal(s.fetchArchive().files, 1)
  assert.deepEqual(readdirSync(far), [])
  s.close()
})

test('sleepDialogue fades a conversation to the user\'s words, with no model', async () => {
  const path = folder()
  Store.create(path, 'test-model', 4).close()
  Store.setSetting(path, 'sleep.fade_batch', '1')
  const s = Store.open(path)
  const round = 'user: My sister Ana arrives from Lisbon on June 3rd.\nassistant: Lovely! You could plan a dinner, a walk by the river and a visit to the market, and ask what she would enjoy most.'
  const id = s.write(round, [1, 0, 0, 0])
  s.flush()
  s.advanceAgentClock(70 * 3600 * 1e6)
  await s.sleepDialogue()
  await s.sleepDialogue()
  assert.equal(s.current(id).text, 'user: My sister Ana arrives from Lisbon on June 3rd.')
  assert.equal(s.recallDetail(id, 0).text, round, 'the whole round in the archive')
  s.close()
})

test('keyed facts replace by key, and the walk follows them', () => {
  const s = Store.create(folder(), 'test-model', 4)
  assert.equal(s.writeKeyed('Maya | city', 'Maya lives in Lisbon', [1, 0, 0, 0]).what, 'written')
  const r = s.writeKeyed('maya | home city', 'Maya moved to Porto', [1, 0.1, 0, 0])
  assert.equal(r.what, 'replaced', 'a key written a little differently finds the same fact')
  assert.equal(s.replacedVersion(r.id).text, 'Maya lives in Lisbon', 'what it said before')
  s.writeKeyed('Porto | country', 'Porto is in Portugal', [0, 1, 0, 0])
  assert.deepEqual(s.factsAbout('maya').map((f) => f.text), ['Maya moved to Porto'])
  assert.ok(s.factsNamedIn(['Maya moved to Porto']).some((f) => f.text === 'Porto is in Portugal'))
  s.close()
})

test('a store in Silt\'s format is migrated into Varvo\'s', () => {
  const src = folder()
  const dst = folder()
  cpSync(new URL('../../varvo-core/tests/silt-stores/plain', import.meta.url), src, { recursive: true })
  assert.throws(() => Store.open(src), /varvo migrate/)
  const r = Store.migrate(src, dst)
  assert.ok(r.memories >= 43 && r.keysRecomputed >= 2, JSON.stringify(r))
  const s = Store.open(dst)
  assert.equal(s.getState('step').value, '3')
  s.close()
})

test('one rotation seed: stores of the same embeddings recall alike', () => {
  const recalled = () => {
    const s = Store.create(folder(), 'test-model', 4, { rotationSeed: 1 })
    s.writeMany(Array.from({ length: 40 }, (_, i) => `note ${i}`), Array.from({ length: 40 }, (_, i) => e(i)))
    s.flush()
    const hits = s.recall('note', e(3.5), 10).map((h) => [h.text, h.similarity])
    s.close()
    return hits
  }
  assert.deepEqual(recalled(), recalled())
  assert.throws(() => Store.create(folder(), 'test-model', 4, { rotationSeed: -1 }), /rotationSeed is 0 or more/)
})

test('a memory standing for a file is recalled by its kind', () => {
  const s = Store.create(folder(), 'test-model', 4, { rotationSeed: 1 })
  s.writeMany(Array.from({ length: 20 }, (_, i) => `note ${i}`), Array.from({ length: 20 }, (_, i) => e(i)))
  const media = '{"type":"image/png","uri":"photos/cat.png"}'
  const id = s.write('a cat on a sofa', [0, 0, 0, 1], { media })
  s.flush()
  const hits = s.search('cat', e(1), { k: 3, kinds: ['image'] })
  assert.equal(hits.length, 1)
  assert.equal(hits[0].id, id)
  assert.equal(hits[0].media, media)
  assert.ok(s.search('cat', e(1), { k: 3, kinds: ['text'] }).every((h) => h.id !== id && h.media === undefined))
  assert.throws(() => s.write('x', e(2), { media: '{"type":"png"}' }), /media is JSON/)
  s.close()
})

test('a hit is stale once a file in its anchors changes', () => {
  const dir = mkdtempSync(join(tmpdir(), 'varvo-node-anchor-'))
  const cfg = join(dir, 'deploy.toml')
  writeFileSync(cfg, "region = 'eu-west-2'")
  const s = Store.create(join(dir, 's'), 'test-model', 4)
  const provenance = JSON.stringify({ origin: 'node', anchors: JSON.parse(varvo.fileAnchors([cfg])) })
  const id = s.write('deploys go to eu-west-2', e(1), { provenance })
  s.flush()
  const hit = () => s.search('deploys', e(1), { k: 1 })[0]
  assert.equal(hit().id, id)
  assert.equal(hit().stale, false)
  writeFileSync(cfg, "region = 'us-east-1' # moved")
  assert.equal(hit().stale, true)
  assert.deepEqual(s.assembleContext('deploys', e(1), 500).stale, [true], 'context marks it too')
  s.close()
})

test('a source alone sets the trust it may claim; embeddings must be finite', () => {
  const s = Store.create(folder(), 'test-model', 4)
  const id = s.write('a note of the agent', e(1), { source: 'agent' })
  s.flush()
  assert.equal(s.current(id).trust, 2)
  const page = s.write('a page', e(2), { source: 'web' })
  s.flush()
  assert.equal(s.current(page).trust, 0)
  for (const bad of [[NaN, 0, 0, 0], [Infinity, 0, 0, 0], [1e38, 1e38, 1e38, 1e38]]) {
    assert.throws(() => s.write('bad', bad), /BadInput/)
    assert.throws(() => s.recall('bad', bad, 1), /BadInput/)
  }
  s.close()
})
