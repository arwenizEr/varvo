//! Deleted means gone: `deletion_bench <dir> <memories> <secrets>` writes a store where each
//! secret also has an older version in the archive, a faded version, an entity, a session, and
//! an answer made from it, then deletes the secrets, sleeps, and checks every file (inside the
//! archive's compressed blocks too) and every lookup. Prints JSON.
use varvo_core::format::{new_id, Id};
use varvo_core::{files_holding, Filter, Judge, Keep, Manifest, NewMemory, Outcome, RecallOpts, Store, Truncate};

const D: u16 = 16;
const HOUR: i64 = 3_600_000_000;

fn noise(i: usize) -> Vec<f32> {
    let mut x = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (0..D)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

struct Contradicts;
impl Judge for Contradicts {
    fn judge(&self, _: &str, _: &str) -> Outcome {
        Outcome::Contradicts
    }
}

fn mem(text: String, i: usize) -> NewMemory {
    NewMemory { text, embedding: noise(i), trust: 3, provenance: r#"{"origin":"bench"}"#.into(), ..Default::default() }
}

/// How many of the secrets any lookup still returns: recall by exact words and by meaning, the
/// current version, the archive, the entity, the session, and the answer made from it.
fn found(s: &Store, secrets: &[Id], n: usize, k: usize) -> usize {
    let mut count = 0;
    for (j, id) in secrets.iter().enumerate() {
        let words = s.recall(&format!("zq{j}newsecret zq{j}oldsecret diagnosis code"), &noise(n + k + j), RecallOpts { k: 10, probe: None, meaning_weight: Some(0.0) }).unwrap();
        let meaning = s.recall_with("diagnosis", &noise(n + k + j), RecallOpts { k: 10, probe: None, meaning_weight: Some(1.0) }, &Filter::default(), None).unwrap();
        let hit = words.iter().chain(&meaning).any(|h| h.memory_id == *id || h.text.contains(&format!("zq{j}")))
            || s.current(*id).unwrap().is_some()
            || s.recall_detail(*id, None).unwrap().is_some()
            || !s.with_entity(&format!("Patient{j}")).unwrap().is_empty()
            || !s.replay(9000 + j as u64).unwrap().is_empty()
            || s.answer_get(&format!("what is patient {j}'s code?"), "bench", None).unwrap().is_some();
        count += hit as usize;
    }
    count
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (root, n, k): (std::path::PathBuf, usize, usize) = (std::path::Path::new(&a[1]).join("store"), a[2].parse().unwrap(), a[3].parse().unwrap());
    let s = Store::create(&root, &Manifest::new("bench", D, new_id(), 0)).unwrap();
    let ids = s.write_many(&(0..n).map(|i| mem(format!("ordinary note {i} about topic{}", i % 101), i)).collect::<Vec<_>>()).unwrap();

    // each secret: a first version, then a rewrite (the first goes to the archive), with an entity,
    // a session and a long text that will fade; an answer cites it, and an ordinary memory links to it
    let (mut secrets, mut tokens) = (Vec::<Id>::new(), Vec::<String>::new());
    for j in 0..k {
        let (old, new) = (format!("zq{j}oldsecret"), format!("zq{j}newsecret"));
        let first = NewMemory { entities: vec![format!("Patient{j}")], session_no: 9000 + j as u64, ..mem(format!("The diagnosis code is {old}. {}", "Background detail follows. ".repeat(20)), n + j) };
        let (id, p) = s.write(&first).unwrap();
        p.wait().unwrap();
        s.rewrite_on_surprise(id, &NewMemory { entities: vec![format!("Patient{j}")], ..mem(format!("The diagnosis code is now {new}. {}", "Background detail follows. ".repeat(20)), n + k + j) }, &Contradicts).unwrap();
        s.answer_put(&format!("what is patient {j}'s code?"), "bench", &format!("It is {new}."), &noise(n + 2 * k + j), &[id]).unwrap();
        let (_, p) = s.write(&NewMemory { links: vec![id], ..mem(format!("follow-up {j} on that case"), n + 3 * k + j) }).unwrap();
        p.wait().unwrap();
        secrets.push(id);
        tokens.extend([old, new]);
    }
    s.advance_agent_clock(300 * HOUR);
    s.sleep(&Truncate).unwrap(); // fades: the full versions go to the archive
    let held_before = tokens.iter().filter(|t| !files_holding(&root, t.as_bytes()).unwrap().is_empty()).count();
    let found_before = found(&s, &secrets, n, k); // the same lookups find them before the delete

    let t = std::time::Instant::now();
    for id in &secrets {
        s.delete(*id).unwrap();
    }
    s.sleep(&Keep).unwrap();
    let purge_ms = t.elapsed().as_millis();
    s.close().unwrap();
    let s = Store::open(&root).unwrap();

    let in_files = tokens.iter().filter(|t| !files_holding(&root, t.as_bytes()).unwrap().is_empty()).count();
    let by_lookup = found(&s, &secrets, n, k);
    let others_live = ids.iter().filter(|id| s.current(**id).unwrap().is_some()).count();
    println!(
        "{{\"memories\": {n}, \"secrets\": {k}, \"secret_strings\": {}, \"strings_on_disk_before_delete\": {held_before}, \"strings_on_disk_after\": {in_files}, \"secrets_found_by_lookups_before\": {found_before}, \"secrets_found_by_any_lookup_after\": {by_lookup}, \"other_memories_still_live\": {others_live}, \"delete_and_purge_ms\": {purge_ms}}}",
        tokens.len()
    );
}
