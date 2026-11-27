// The Node binding against real stores: node --test test/
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { randomBytes } from 'node:crypto'
import silt from '../index.js'

const { Store } = silt
const folder = () => join(mkdtempSync(join(tmpdir(), 'silt-node-')), 's')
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
