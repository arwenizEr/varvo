// Type-checked, not run: the published types fit how the guide uses them (npm run typecheck).
import { Store, type Hit, type SleepReport } from '../index.js'

const store: Store = Store.create('/tmp/varvo-types', 'bge-small-en-v1.5', 384, { passphrase: 'phrase' })
const id: string = store.write('a fact', new Array(384).fill(0.1), { trust: 2, source: 'agent', keep: ['fact'] })
const hits: Hit[] = store.recall('fact', new Array(384).fill(0.1), 5)
const first: string | undefined = hits[0]?.text
const report: Promise<SleepReport> = store.sleep()
store.current(id)?.level
store.close()
void first, report
