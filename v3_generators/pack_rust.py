"""MIT v3 Rust Systems & Algorithms Pack (10 unique zero-unsafe tasks, verified under `rustc --edition=2021 --test -O -D warnings`).

License: MIT.
"""
from __future__ import annotations

from typing import Any


def _rs_prompt(title: str, spec: str, api_sig: str) -> str:
    return (
        f"Implement the following safe Rust 2021 library module: **{title}**.\n\n"
        f"{spec}\n\n"
        f"Your code will be compiled with a hidden test suite using:\n"
        f"`rustc --edition=2021 --test -O -D warnings lib.rs`\n\n"
        f"Required public API:\n```rust\n{api_sig.strip()}\n```\n\n"
        f"Requirements:\n"
        f"- Standard library (`std`) ONLY (no external crates).\n"
        f"- Zero `unsafe` blocks, zero compiler warnings (`-D warnings`), and do NOT define `fn main()`.\n"
        f"- Return only the complete Rust code inside a single ```rust``` code block."
    )


def build_rust_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 1. Index-Based Slab O(1) LRU Cache (Safe Rust, zero unsafe!)
    sig = """pub struct LruCache<K, V> { /* ... */ }

impl<K: Eq + std::hash::Hash + Clone, V> LruCache<K, V> {
    pub fn new(capacity: usize) -> Self;
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
    pub fn get(&mut self, key: &K) -> Option<&V>;
    pub fn put(&mut self, key: K, val: V) -> Option<V>; /* returns previous val if key existed */
}"""
    spec = (
        "Implement an O(1) **LRU Cache** in 100% safe Rust (zero `unsafe`!) using an index-based slab doubly-linked list + `HashMap`:\n"
        "- Handle `capacity == 0` gracefully (never panics, stores nothing).\n"
        "- `put(k, v)`: if `k` already exists, update its value, move to MRU, and return `Some(old_val)`; otherwise insert as MRU (evicting LRU if full) and return `None`.\n"
        "- `get(&k)`: move to MRU and return `Some(&V)` if present, else `None`."
    )
    harness = r"""
    #[test]
    fn test_lru_slab_oracle() {
        let mut z = LruCache::<u64, i64>::new(0);
        assert_eq!(z.put(1, 10), None);
        assert_eq!(z.get(&1), None);
        assert!(z.is_empty());

        let cap = 24usize;
        let mut c = LruCache::new(cap);
        let mut orc: Vec<(u64, i64, u64)> = Vec::new();
        let mut clock = 1u64;
        let mut rs = 0xDEADBEEF12345678u64;
        let mut rnd = || { rs = rs.wrapping_mul(6364136223846793005).wrapping_add(1); rs };

        for _ in 0..8000 {
            let k = rnd() % 48;
            if rnd() & 1 == 0 {
                let got = c.get(&k).copied();
                if let Some(e) = orc.iter_mut().find(|x| x.0 == k) {
                    assert_eq!(got, Some(e.1));
                    e.2 = clock; clock += 1;
                } else {
                    assert_eq!(got, None);
                }
            } else {
                let v = rnd() as i64;
                let prev = c.put(k, v);
                if let Some(e) = orc.iter_mut().find(|x| x.0 == k) {
                    assert_eq!(prev, Some(e.1));
                    e.1 = v; e.2 = clock; clock += 1;
                } else {
                    assert_eq!(prev, None);
                    if orc.len() == cap {
                        let min_i = orc.iter().enumerate().min_by_key(|(_, x)| x.2).unwrap().0;
                        orc.remove(min_i);
                    }
                    orc.push((k, v, clock)); clock += 1;
                }
            }
            assert_eq!(c.len(), orc.len());
        }
    }
"""
    ref = r"""use std::collections::HashMap;
use std::hash::Hash;

struct Entry<K, V> {
    key: K,
    val: V,
    prev: Option<usize>,
    next: Option<usize>,
}

pub struct LruCache<K, V> {
    cap: usize,
    map: HashMap<K, usize>,
    nodes: Vec<Option<Entry<K, V>>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl<K: Eq + Hash + Clone, V> LruCache<K, V> {
    pub fn new(capacity: usize) -> Self {
        Self {
            cap: capacity,
            map: HashMap::with_capacity(capacity),
            nodes: Vec::with_capacity(capacity),
            free: Vec::new(),
            head: None,
            tail: None,
        }
    }

    pub fn len(&self) -> usize { self.map.len() }
    pub fn is_empty(&self) -> bool { self.map.is_empty() }

    fn detach(&mut self, idx: usize) {
        let (prev, next) = {
            let n = self.nodes[idx].as_mut().unwrap();
            (n.prev.take(), n.next.take())
        };
        match prev {
            Some(p) => self.nodes[p].as_mut().unwrap().next = next,
            None => self.head = next,
        }
        match next {
            Some(nx) => self.nodes[nx].as_mut().unwrap().prev = prev,
            None => self.tail = prev,
        }
    }

    fn push_front(&mut self, idx: usize) {
        let old_head = self.head;
        {
            let n = self.nodes[idx].as_mut().unwrap();
            n.prev = None;
            n.next = old_head;
        }
        match old_head {
            Some(h) => self.nodes[h].as_mut().unwrap().prev = Some(idx),
            None => self.tail = Some(idx),
        }
        self.head = Some(idx);
    }

    pub fn get(&mut self, key: &K) -> Option<&V> {
        let &idx = self.map.get(key)?;
        self.detach(idx);
        self.push_front(idx);
        Some(&self.nodes[idx].as_ref().unwrap().val)
    }

    pub fn put(&mut self, key: K, val: V) -> Option<V> {
        if self.cap == 0 { return None; }
        if let Some(&idx) = self.map.get(&key) {
            self.detach(idx);
            self.push_front(idx);
            let old = std::mem::replace(&mut self.nodes[idx].as_mut().unwrap().val, val);
            return Some(old);
        }
        if self.map.len() == self.cap {
            if let Some(ev) = self.tail {
                self.detach(ev);
                let old_entry = self.nodes[ev].take().unwrap();
                self.map.remove(&old_entry.key);
                self.free.push(ev);
            }
        }
        let idx = if let Some(slot) = self.free.pop() {
            self.nodes[slot] = Some(Entry { key: key.clone(), val, prev: None, next: None });
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(Some(Entry { key: key.clone(), val, prev: None, next: None }));
            slot
        };
        self.map.insert(key, idx);
        self.push_front(idx);
        None
    }
}
"""
    tasks.append({"id": "rs_lru_slab", "kind": "rust", "domain": "datastructures", "title": "Safe Index-Based Slab O(1) LRU Cache", "prompt": _rs_prompt("Safe Index-Based Slab O(1) LRU Cache", spec, sig), "harness_code": harness, "ref_code": ref})

    # 2. Exact Myers O(ND) Shortest Edit Script Diff
    sig = """#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiffOp<T> {
    Equal(T),
    Delete(T),
    Insert(T),
}

pub fn myers_diff<T: Eq + Clone>(a: &[T], b: &[T]) -> Vec<DiffOp<T>>;"""
    spec = (
        "Implement Eugene Myers' **O(ND) Shortest Edit Script (SES)** diff algorithm (`myers_diff`):\n"
        "- Return a minimal sequence of `DiffOp::Equal`, `DiffOp::Delete`, and `DiffOp::Insert` transforming `a` into `b`.\n"
        "- Applying `Equal` + `Delete` MUST reconstruct `a` exactly; applying `Equal` + `Insert` MUST reconstruct `b` exactly.\n"
        "- Total `Delete + Insert` count MUST equal the exact minimum edit distance (Levenshtein with unit insert/delete, no substitute) across random fuzzed pairs!"
    )
    harness = r"""
    fn min_edit_dp<T: Eq>(a: &[T], b: &[T]) -> usize {
        let (n, m) = (a.len(), b.len());
        let mut dp = vec![vec![0usize; m + 1]; n + 1];
        for i in 0..=n { dp[i][0] = i; }
        for j in 0..=m { dp[0][j] = j; }
        for i in 1..=n {
            for j in 1..=m {
                dp[i][j] = if a[i-1] == b[j-1] { dp[i-1][j-1] } else { 1 + dp[i-1][j].min(dp[i][j-1]) };
            }
        }
        dp[n][m]
    }

    #[test]
    fn test_myers_oracle() {
        let cases: &[(&[u8], &[u8])] = &[
            (b"", b""),
            (b"abc", b""),
            (b"", b"xyz"),
            (b"ABCABBA", b"CBABAC"),
            (b"same", b"same"),
        ];
        for &(a, b) in cases {
            let ops = myers_diff(a, b);
            let ra: Vec<u8> = ops.iter().filter_map(|o| match o { DiffOp::Equal(x) | DiffOp::Delete(x) => Some(*x), _ => None }).collect();
            let rb: Vec<u8> = ops.iter().filter_map(|o| match o { DiffOp::Equal(x) | DiffOp::Insert(x) => Some(*x), _ => None }).collect();
            let edits = ops.iter().filter(|o| !matches!(o, DiffOp::Equal(_))).count();
            assert_eq!(ra, a);
            assert_eq!(rb, b);
            assert_eq!(edits, min_edit_dp(a, b));
        }

        let mut rs = 0x123456789ABCDEFu64;
        let mut rnd = || { rs = rs.wrapping_mul(6364136223846793005).wrapping_add(1); rs };
        for _ in 0..150 {
            let la = (rnd() % 35) as usize;
            let lb = (rnd() % 35) as usize;
            let a: Vec<u8> = (0..la).map(|_| (rnd() % 5) as u8).collect();
            let b: Vec<u8> = (0..lb).map(|_| (rnd() % 5) as u8).collect();
            let ops = myers_diff(&a, &b);
            let ra: Vec<u8> = ops.iter().filter_map(|o| match o { DiffOp::Equal(x) | DiffOp::Delete(x) => Some(*x), _ => None }).collect();
            let rb: Vec<u8> = ops.iter().filter_map(|o| match o { DiffOp::Equal(x) | DiffOp::Insert(x) => Some(*x), _ => None }).collect();
            let edits = ops.iter().filter(|o| !matches!(o, DiffOp::Equal(_))).count();
            assert_eq!(ra, a);
            assert_eq!(rb, b);
            assert_eq!(edits, min_edit_dp(&a, &b));
        }
    }
"""
    ref = r"""#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiffOp<T> {
    Equal(T),
    Delete(T),
    Insert(T),
}

pub fn myers_diff<T: Eq + Clone>(a: &[T], b: &[T]) -> Vec<DiffOp<T>> {
    if a.is_empty() && b.is_empty() { return Vec::new(); }
    let n = a.len() as isize;
    let m = b.len() as isize;
    let max = (n + m) as usize;
    let offset = max as isize;
    let mut v = vec![0isize; 2 * max + 2];
    let mut trace: Vec<Vec<isize>> = Vec::new();

    'outer: for d in 0..=max as isize {
        trace.push(v.clone());
        let mut k = -d;
        while k <= d {
            let idx = (k + offset) as usize;
            let mut x = if k == -d || (k != d && v[idx - 1] < v[idx + 1]) {
                v[idx + 1]
            } else {
                v[idx - 1] + 1
            };
            let mut y = x - k;
            while x < n && y < m && a[x as usize] == b[y as usize] {
                x += 1;
                y += 1;
            }
            v[idx] = x;
            if x >= n && y >= m {
                break 'outer;
            }
            k += 2;
        }
    }

    let mut ops = Vec::new();
    let (mut x, mut y) = (n, m);
    for d in (0..trace.len()).rev() {
        let v_prev = &trace[d];
        let d_i = d as isize;
        let k = x - y;
        let prev_k = if d_i == 0 {
            0
        } else if k == -d_i || (k != d_i && v_prev[(k - 1 + offset) as usize] < v_prev[(k + 1 + offset) as usize]) {
            k + 1
        } else {
            k - 1
        };
        let prev_x = if d_i == 0 { 0 } else { v_prev[(prev_k + offset) as usize] };
        let prev_y = prev_x - prev_k;
        while x > prev_x && y > prev_y {
            ops.push(DiffOp::Equal(a[(x - 1) as usize].clone()));
            x -= 1;
            y -= 1;
        }
        if d_i > 0 {
            if x == prev_x {
                ops.push(DiffOp::Insert(b[(y - 1) as usize].clone()));
                y -= 1;
            } else {
                ops.push(DiffOp::Delete(a[(x - 1) as usize].clone()));
                x -= 1;
            }
        }
    }
    ops.reverse();
    ops
}
"""
    tasks.append({"id": "rs_myers_diff", "kind": "rust", "domain": "algorithms", "title": "Myers O(ND) Shortest-Edit-Script Diff", "prompt": _rs_prompt("Myers O(ND) Shortest-Edit-Script Diff", spec, sig), "harness_code": harness, "ref_code": ref})

    # 3. Strict RFC 8259 JSON DOM Parser (with UTF-16 Surrogates & Depth Limit)
    sig = """use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

pub fn parse_json(input: &str, max_depth: usize) -> Result<JsonValue, String>;"""
    spec = (
        "Implement a strict **RFC 8259 JSON parser** (`parse_json(input, max_depth)`):\n"
        "- Handle all escapes including `\\uXXXX` and **UTF-16 surrogate pairs** (e.g., `\\uD83D\\uDE80` → `🚀`), rejecting lone/unpaired surrogates.\n"
        "- Reject leading zeros (`01`), trailing commas, single quotes, unescaped control characters (`< 0x20`), trailing junk after the root value, and nesting exceeding `max_depth`.\n"
        "- Return `Err(...)` cleanly on every malformed input (never panic!)."
    )
    harness = r"""
    #[test]
    fn test_json_strict() {
        let v = parse_json(r#"{"emoji":"\uD83D\uDE80","nums":[0,-12.5,1e-3],"ok":true,"n":null}"#, 16).unwrap();
        if let JsonValue::Object(m) = v {
            assert_eq!(m.get("emoji"), Some(&JsonValue::String("🚀".to_string())));
            assert_eq!(m.get("ok"), Some(&JsonValue::Bool(true)));
            assert_eq!(m.get("n"), Some(&JsonValue::Null));
            if let Some(JsonValue::Array(arr)) = m.get("nums") {
                assert_eq!(arr.len(), 3);
            } else { panic!("expected array"); }
        } else { panic!("expected object"); }

        /* Strict rejections */
        for bad in [
            "", "01", "[1,]", "{\"a\":1,}", "'hi'", "\"\\uD83D\"", "\"\\uDC00\"",
            "\"raw\nnewline\"", "true false", "[[[1]]]", "-", ".5", "1.",
        ] {
            let depth = if bad == "[[[1]]]" { 2 } else { 16 };
            assert!(parse_json(bad, depth).is_err(), "should reject: {}", bad);
        }
        assert!(parse_json("[[[1]]]", 3).is_ok());
    }
"""
    ref = r"""use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
    max_depth: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn peek(&self) -> Option<u8> { self.b.get(self.i).copied() }
    fn parse_val(&mut self, depth: usize) -> Result<JsonValue, String> {
        self.skip_ws();
        match self.peek().ok_or("eof")? {
            b'n' => { self.expect_lit(b"null")?; Ok(JsonValue::Null) }
            b't' => { self.expect_lit(b"true")?; Ok(JsonValue::Bool(true)) }
            b'f' => { self.expect_lit(b"false")?; Ok(JsonValue::Bool(false)) }
            b'"' => Ok(JsonValue::String(self.parse_str()?)),
            b'[' => self.parse_arr(depth + 1),
            b'{' => self.parse_obj(depth + 1),
            b'-' | b'0'..=b'9' => Ok(JsonValue::Number(self.parse_num()?)),
            _ => Err("unexpected char".into()),
        }
    }
    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.b[self.i..].starts_with(lit) { self.i += lit.len(); Ok(()) } else { Err("bad lit".into()) }
    }
    fn read_hex4(&mut self) -> Result<u16, String> {
        if self.i + 4 > self.b.len() { return Err("short unicode".into()); }
        let s = std::str::from_utf8(&self.b[self.i..self.i+4]).map_err(|_| "utf8")?;
        let v = u16::from_str_radix(s, 16).map_err(|_| "hex")?;
        self.i += 4;
        Ok(v)
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.i += 1; // '"'
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' { self.i += 1; return Ok(out); }
            if c < 0x20 { return Err("unescaped ctrl".into()); }
            if c == b'\\' {
                self.i += 1;
                let esc = self.peek().ok_or("eof in esc")?;
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0C'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.read_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u1) {
                            if !self.b[self.i..].starts_with(b"\\u") { return Err("lone high surrogate".into()); }
                            self.i += 2;
                            let u2 = self.read_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&u2) { return Err("bad low surrogate".into()); }
                            let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                            out.push(char::from_u32(cp).ok_or("bad cp")?);
                        } else if (0xDC00..=0xDFFF).contains(&u1) {
                            return Err("lone low surrogate".into());
                        } else {
                            out.push(char::from_u32(u1 as u32).ok_or("bad cp")?);
                        }
                    }
                    _ => return Err("bad escape".into()),
                }
            } else {
                let s = std::str::from_utf8(&self.b[self.i..]).map_err(|_| "utf8")?;
                let ch = s.chars().next().ok_or("eof")?;
                out.push(ch);
                self.i += ch.len_utf8();
            }
        }
        Err("unterminated string".into())
    }
    fn parse_num(&mut self) -> Result<f64, String> {
        let start = self.i;
        if self.peek() == Some(b'-') { self.i += 1; }
        match self.peek().ok_or("bad num")? {
            b'0' => {
                self.i += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) { return Err("leading zero".into()); }
            }
            b'1'..=b'9' => { while matches!(self.peek(), Some(b'0'..=b'9')) { self.i += 1; } }
            _ => return Err("bad num".into()),
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) { return Err("bad frac".into()); }
            while matches!(self.peek(), Some(b'0'..=b'9')) { self.i += 1; }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) { self.i += 1; }
            if !matches!(self.peek(), Some(b'0'..=b'9')) { return Err("bad exp".into()); }
            while matches!(self.peek(), Some(b'0'..=b'9')) { self.i += 1; }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "utf8")?;
        let f: f64 = s.parse().map_err(|_| "f64")?;
        if !f.is_finite() { return Err("non-finite".into()); }
        Ok(f)
    }
    fn parse_arr(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > self.max_depth { return Err("depth".into()); }
        self.i += 1;
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') { self.i += 1; return Ok(JsonValue::Array(arr)); }
        loop {
            arr.push(self.parse_val(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => { self.i += 1; return Ok(JsonValue::Array(arr)); }
                _ => return Err("bad array".into()),
            }
        }
    }
    fn parse_obj(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > self.max_depth { return Err("depth".into()); }
        self.i += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') { self.i += 1; return Ok(JsonValue::Object(map)); }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') { return Err("expected key".into()); }
            let k = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') { return Err("expected colon".into()); }
            self.i += 1;
            let v = self.parse_val(depth)?;
            map.insert(k, v);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => { self.i += 1; return Ok(JsonValue::Object(map)); }
                _ => return Err("bad obj".into()),
            }
        }
    }
}

pub fn parse_json(input: &str, max_depth: usize) -> Result<JsonValue, String> {
    let mut p = Parser { b: input.as_bytes(), i: 0, max_depth };
    let v = p.parse_val(0)?;
    p.skip_ws();
    if p.i != p.b.len() { return Err("trailing".into()); }
    Ok(v)
}
"""
    tasks.append({"id": "rs_json_dom", "kind": "rust", "domain": "parsers", "title": "Strict RFC 8259 JSON Parser with Surrogate Pairs", "prompt": _rs_prompt("Strict RFC 8259 JSON Parser with Surrogate Pairs", spec, sig), "harness_code": harness, "ref_code": ref})

    # 4. Thompson NFA Linear-Time Regex Engine
    sig = """pub struct Regex { /* ... */ }

impl Regex {
    pub fn compile(pattern: &str) -> Result<Self, String>;
    /* Full-string match in O(N * M) worst-case time (zero catastrophic backtracking!) */
    pub fn is_match(&self, text: &str) -> bool;
}"""
    spec = (
        "Implement a **Thompson NFA linear-time full-string regex engine** in safe Rust:\n"
        "- Support literals, `.` (any char), `*`, `+`, `?`, alternation `|`, grouping `(...)`, character classes `[abc]`, `[a-z]`, `[^a-z]`, and `\\` escapes.\n"
        "- Return `Err(...)` on unbalanced parentheses or trailing invalid quantifiers.\n"
        "- Must evaluate Cox's classic ReDoS killer `\"a?\" * 25 + \"a\" * 25` against `\"a\" * 25` in milliseconds!"
    )
    harness = r"""
    #[test]
    fn test_regex_nfa() {
        let r1 = Regex::compile("(ab|cd)+e?").unwrap();
        assert!(r1.is_match("ab"));
        assert!(r1.is_match("abcdabe"));
        assert!(!r1.is_match("e"));
        assert!(!r1.is_match("abc"));

        let r2 = Regex::compile("[a-z]+_[0-9]+\\.rs").unwrap();
        assert!(r2.is_match("foo_42.rs"));
        assert!(!r2.is_match("foo_42Xrs"));
        assert!(!r2.is_match("FOO_42.rs"));

        let r3 = Regex::compile("[^0-9]+").unwrap();
        assert!(r3.is_match("abc"));
        assert!(!r3.is_match("a1b"));

        /* Cox's ReDoS killer: a?^25 a^25 */
        let pat = format!("{}{}", "a?".repeat(25), "a".repeat(25));
        let r_hard = Regex::compile(&pat).unwrap();
        assert!(r_hard.is_match(&"a".repeat(25)));
        assert!(!r_hard.is_match(&"a".repeat(24)));

        assert!(Regex::compile("(abc").is_err());
        assert!(Regex::compile("*abc").is_err());
    }
"""
    ref = r"""#[derive(Clone)]
enum Matcher {
    Any,
    Lit(char),
    Class { neg: bool, ranges: Vec<(char, char)> },
}

impl Matcher {
    fn matches(&self, c: char) -> bool {
        match self {
            Matcher::Any => true,
            Matcher::Lit(x) => *x == c,
            Matcher::Class { neg, ranges } => {
                let hit = ranges.iter().any(|&(lo, hi)| c >= lo && c <= hi);
                if *neg { !hit } else { hit }
            }
        }
    }
}

enum State {
    Match,
    Step(Matcher, usize),
    Split(usize, usize),
}

pub struct Regex {
    states: Vec<State>,
    start: usize,
}

struct Compiler {
    chars: Vec<char>,
    pos: usize,
    states: Vec<State>,
}

impl Compiler {
    fn push(&mut self, s: State) -> usize {
        let id = self.states.len();
        self.states.push(s);
        id
    }
    fn patch(&mut self, list: &[usize], target: usize) {
        for &idx in list {
            match &mut self.states[idx] {
                State::Step(_, out) => *out = target,
                State::Split(o1, o2) => {
                    if *o1 == usize::MAX { *o1 = target; }
                    if *o2 == usize::MAX { *o2 = target; }
                }
                State::Match => {}
            }
        }
    }
    fn parse_alt(&mut self) -> Result<(usize, Vec<usize>), String> {
        let (mut s1, mut o1) = self.parse_concat()?;
        while self.pos < self.chars.len() && self.chars[self.pos] == '|' {
            self.pos += 1;
            let (s2, o2) = self.parse_concat()?;
            let sp = self.push(State::Split(s1, s2));
            s1 = sp;
            o1.extend(o2);
        }
        Ok((s1, o1))
    }
    fn parse_concat(&mut self) -> Result<(usize, Vec<usize>), String> {
        let mut start: Option<usize> = None;
        let mut outs: Vec<usize> = Vec::new();
        while self.pos < self.chars.len() && !matches!(self.chars[self.pos], ')' | '|') {
            let (s, o) = self.parse_quant()?;
            if start.is_none() {
                start = Some(s);
                outs = o;
            } else {
                self.patch(&outs, s);
                outs = o;
            }
        }
        if let Some(st) = start {
            Ok((st, outs))
        } else {
            let eps = self.push(State::Split(usize::MAX, usize::MAX));
            Ok((eps, vec![eps]))
        }
    }
    fn parse_quant(&mut self) -> Result<(usize, Vec<usize>), String> {
        let (mut s, mut o) = self.parse_atom()?;
        while self.pos < self.chars.len() && matches!(self.chars[self.pos], '*' | '+' | '?') {
            let q = self.chars[self.pos];
            self.pos += 1;
            match q {
                '*' => {
                    let sp = self.push(State::Split(s, usize::MAX));
                    self.patch(&o, sp);
                    s = sp;
                    o = vec![sp];
                }
                '+' => {
                    let sp = self.push(State::Split(s, usize::MAX));
                    self.patch(&o, sp);
                    o = vec![sp];
                }
                '?' => {
                    let sp = self.push(State::Split(s, usize::MAX));
                    o.push(sp);
                    s = sp;
                }
                _ => unreachable!(),
            }
        }
        Ok((s, o))
    }
    fn parse_class(&mut self) -> Result<Matcher, String> {
        self.pos += 1; // '['
        let neg = if self.pos < self.chars.len() && self.chars[self.pos] == '^' { self.pos += 1; true } else { false };
        let mut ranges = Vec::new();
        let mut closed = false;
        while self.pos < self.chars.len() {
            if self.chars[self.pos] == ']' { self.pos += 1; closed = true; break; }
            let lo = self.read_class_char()?;
            if self.pos + 1 < self.chars.len() && self.chars[self.pos] == '-' && self.chars[self.pos + 1] != ']' {
                self.pos += 1;
                let hi = self.read_class_char()?;
                ranges.push((lo, hi));
            } else {
                ranges.push((lo, lo));
            }
        }
        if !closed { return Err("unclosed [".into()); }
        Ok(Matcher::Class { neg, ranges })
    }
    fn read_class_char(&mut self) -> Result<char, String> {
        let c = self.chars[self.pos];
        self.pos += 1;
        if c == '\\' {
            if self.pos >= self.chars.len() { return Err("dangling \\".into()); }
            let e = self.chars[self.pos];
            self.pos += 1;
            Ok(e)
        } else {
            Ok(c)
        }
    }
    fn parse_atom(&mut self) -> Result<(usize, Vec<usize>), String> {
        let c = self.chars[self.pos];
        match c {
            '*' | '+' | '?' => Err("unexpected quantifier".into()),
            '(' => {
                self.pos += 1;
                let res = self.parse_alt()?;
                if self.pos >= self.chars.len() || self.chars[self.pos] != ')' { return Err("unclosed (".into()); }
                self.pos += 1;
                Ok(res)
            }
            '[' => {
                let m = self.parse_class()?;
                let id = self.push(State::Step(m, usize::MAX));
                Ok((id, vec![id]))
            }
            '.' => {
                self.pos += 1;
                let id = self.push(State::Step(Matcher::Any, usize::MAX));
                Ok((id, vec![id]))
            }
            '\\' => {
                self.pos += 1;
                if self.pos >= self.chars.len() { return Err("dangling \\".into()); }
                let e = self.chars[self.pos];
                self.pos += 1;
                let id = self.push(State::Step(Matcher::Lit(e), usize::MAX));
                Ok((id, vec![id]))
            }
            _ => {
                self.pos += 1;
                let id = self.push(State::Step(Matcher::Lit(c), usize::MAX));
                Ok((id, vec![id]))
            }
        }
    }
}

impl Regex {
    pub fn compile(pattern: &str) -> Result<Self, String> {
        let mut c = Compiler { chars: pattern.chars().collect(), pos: 0, states: Vec::new() };
        let (start, outs) = c.parse_alt()?;
        if c.pos != c.chars.len() { return Err("unexpected )".into()); }
        let m = c.push(State::Match);
        c.patch(&outs, m);
        Ok(Self { states: c.states, start })
    }

    fn add_state(&self, s: usize, cur: &mut Vec<usize>, seen: &mut [u32], gen: u32) {
        let mut stk = vec![s];
        while let Some(u) = stk.pop() {
            if seen[u] == gen { continue; }
            seen[u] = gen;
            match self.states[u] {
                State::Split(a, b) => {
                    if a != usize::MAX { stk.push(a); }
                    if b != usize::MAX && b != a { stk.push(b); }
                }
                _ => cur.push(u),
            }
        }
    }

    pub fn is_match(&self, text: &str) -> bool {
        let mut seen = vec![0u32; self.states.len()];
        let mut gen = 1u32;
        let mut cur = Vec::new();
        let mut nxt = Vec::new();
        self.add_state(self.start, &mut cur, &mut seen, gen);
        for ch in text.chars() {
            gen += 1;
            nxt.clear();
            for &u in &cur {
                if let State::Step(ref m, out) = self.states[u] {
                    if m.matches(ch) {
                        self.add_state(out, &mut nxt, &mut seen, gen);
                    }
                }
            }
            std::mem::swap(&mut cur, &mut nxt);
            if cur.is_empty() { return false; }
        }
        cur.iter().any(|&u| matches!(self.states[u], State::Match))
    }
}
"""
    tasks.append({"id": "rs_regex_nfa", "kind": "rust", "domain": "parsers", "title": "Thompson NFA Linear-Time Regex Engine", "prompt": _rs_prompt("Thompson NFA Linear-Time Regex Engine", spec, sig), "harness_code": harness, "ref_code": ref})

    # 5. Overflow-Free i64 Interval Set using BTreeMap
    sig = """pub struct IntervalSet { /* ... */ }

impl IntervalSet {
    pub fn new() -> Self;
    pub fn add(&mut self, lo: i64, hi: i64);    /* closed [lo, hi]; ignore if lo > hi; coalesce adjacent */
    pub fn remove(&mut self, lo: i64, hi: i64); /* closed [lo, hi]; ignore if lo > hi */
    pub fn contains(&self, x: i64) -> bool;
    pub fn num_ranges(&self) -> usize;
    pub fn total_len(&self) -> u128; /* exact count of covered integers */
}"""
    spec = (
        "Implement a non-overlapping closed-integer `IntervalSet` over the FULL `i64::MIN..=i64::MAX` domain using `BTreeMap` in safe Rust:\n"
        "- Coalesce adjacent ranges `[a, b]` and `[b + 1, c]` without ever overflowing on `i64::MIN` or `i64::MAX`.\n"
        "- `total_len()` returns exact `u128` count (e.g., `i64::MIN..=i64::MAX` has `total_len() == (1u128 << 64)`!)."
    )
    harness = r"""
    #[test]
    fn test_interval_btree() {
        let mut s = IntervalSet::new();
        s.add(i64::MIN, i64::MIN + 10);
        s.add(i64::MAX - 10, i64::MAX);
        assert_eq!(s.num_ranges(), 2);
        assert_eq!(s.total_len(), 22);
        s.add(i64::MIN + 11, i64::MAX - 11);
        assert_eq!(s.num_ranges(), 1);
        assert_eq!(s.total_len(), 1u128 << 64);
        s.remove(0, 0);
        assert_eq!(s.num_ranges(), 2);
        assert!(!s.contains(0) && s.contains(-1) && s.contains(1));
        s.remove(i64::MIN, i64::MAX);
        assert_eq!(s.num_ranges(), 0);
        assert_eq!(s.total_len(), 0);

        let mut bmp = [false; 256];
        let mut rs = 0xCAFEBABE99887766u64;
        let mut rnd = || { rs = rs.wrapping_mul(6364136223846793005).wrapping_add(1); rs };
        for _ in 0..3000 {
            let mut a = (rnd() % 256) as i64 - 128;
            let mut b = (rnd() % 256) as i64 - 128;
            if a > b { std::mem::swap(&mut a, &mut b); }
            if rnd() & 1 == 0 {
                s.add(a, b);
                for x in a..=b { bmp[(x + 128) as usize] = true; }
            } else {
                s.remove(a, b);
                for x in a..=b { bmp[(x + 128) as usize] = false; }
            }
            let cnt = bmp.iter().filter(|&&x| x).count() as u128;
            let mut rngs = 0usize;
            for i in 0..256 {
                assert_eq!(s.contains(i as i64 - 128), bmp[i]);
                if bmp[i] && (i == 0 || !bmp[i - 1]) { rngs += 1; }
            }
            assert_eq!(s.total_len(), cnt);
            assert_eq!(s.num_ranges(), rngs);
        }
    }
"""
    ref = r"""use std::collections::BTreeMap;

pub struct IntervalSet {
    ranges: BTreeMap<i64, i64>,
}

impl IntervalSet {
    pub fn new() -> Self { Self { ranges: BTreeMap::new() } }

    pub fn add(&mut self, mut lo: i64, mut hi: i64) {
        if lo > hi { return; }
        let start_search = lo.saturating_sub(1);
        let mut to_remove = Vec::new();
        if let Some((&pl, &ph)) = self.ranges.range(..=start_search).next_back() {
            if ph >= start_search {
                lo = lo.min(pl);
                hi = hi.max(ph);
                to_remove.push(pl);
            }
        }
        let end_search = hi.saturating_add(1);
        for (&cl, &ch) in self.ranges.range(lo..=end_search) {
            if cl <= hi || (cl as i128) <= (hi as i128) + 1 {
                lo = lo.min(cl);
                hi = hi.max(ch);
                to_remove.push(cl);
            }
        }
        for k in to_remove { self.ranges.remove(&k); }
        self.ranges.insert(lo, hi);
    }

    pub fn remove(&mut self, lo: i64, hi: i64) {
        if lo > hi { return; }
        let mut to_remove = Vec::new();
        let mut to_add = Vec::new();
        if let Some((&pl, &ph)) = self.ranges.range(..=lo).next_back() {
            if ph >= lo {
                to_remove.push(pl);
                if pl < lo { to_add.push((pl, lo - 1)); }
                if ph > hi { to_add.push((hi + 1, ph)); }
            }
        }
        for (&cl, &ch) in self.ranges.range(lo..=hi) {
            to_remove.push(cl);
            if ch > hi { to_add.push((hi + 1, ch)); }
        }
        for k in to_remove { self.ranges.remove(&k); }
        for (a, b) in to_add { self.ranges.insert(a, b); }
    }

    pub fn contains(&self, x: i64) -> bool {
        if let Some((_, &h)) = self.ranges.range(..=x).next_back() {
            x <= h
        } else {
            false
        }
    }

    pub fn num_ranges(&self) -> usize { self.ranges.len() }

    pub fn total_len(&self) -> u128 {
        self.ranges.iter().map(|(&l, &h)| ((h as i128) - (l as i128) + 1) as u128).sum()
    }
}
"""
    tasks.append({"id": "rs_interval_btree", "kind": "rust", "domain": "datastructures", "title": "Overflow-Free Full-Range i64 IntervalSet (BTreeMap)", "prompt": _rs_prompt("Overflow-Free Full-Range i64 IntervalSet (BTreeMap)", spec, sig), "harness_code": harness, "ref_code": ref})

    # 6. Consistent Hash Ring with Virtual Nodes & N Distinct Replicas
    sig = """pub struct HashRing { /* ... */ }

impl HashRing {
    pub fn new(vnodes_per_node: usize) -> Self;
    pub fn add_node(&mut self, node: &str);
    pub fn remove_node(&mut self, node: &str);
    pub fn get_node(&self, key: &str) -> Option<&str>;
    /* Return up to n DISTINCT physical nodes clockwise from key's hash. */
    pub fn get_replicas(&self, key: &str, n: usize) -> Vec<&str>;
}"""
    spec = (
        "Implement a **Consistent Hashing Ring** with configurable virtual nodes (`vnodes_per_node >= 1`):\n"
        "- Use a deterministic 64-bit hash (e.g., FNV-1a + splitmix64 finalizer — do NOT use randomized `RandomState`!) so placement is deterministic and well-balanced.\n"
        "- `add_node` / `remove_node` are idempotent.\n"
        "- `get_replicas(key, n)` walks clockwise around the ring (wrapping around to the start) and returns up to `min(n, num_physical_nodes)` **distinct** physical node names."
    )
    harness = r"""
    #[test]
    fn test_consistent_hash_ring() {
        let mut ring = HashRing::new(100);
        assert_eq!(ring.get_node("k1"), None);
        assert!(ring.get_replicas("k1", 3).is_empty());

        for name in ["node-a", "node-b", "node-c", "node-d"] { ring.add_node(name); }
        ring.add_node("node-a"); // idempotent

        let mut counts = std::collections::HashMap::<String, usize>::new();
        let mut before = Vec::new();
        for i in 0..4000 {
            let k = format!("user:session:{}", i);
            let n = ring.get_node(&k).unwrap().to_string();
            *counts.entry(n.clone()).or_default() += 1;
            before.push(n);
            let reps = ring.get_replicas(&k, 3);
            assert_eq!(reps.len(), 3);
            assert_eq!(reps[0], before.last().unwrap().as_str());
            let uniq: std::collections::HashSet<&str> = reps.iter().copied().collect();
            assert_eq!(uniq.len(), 3);
            assert_eq!(ring.get_replicas(&k, 10).len(), 4);
        }
        for (_, c) in &counts { assert!(*c > 500 && *c < 1500, "poor balance: {}", c); }

        /* Adding a 5th node should move ~20% of keys, NOT 80%! */
        ring.add_node("node-e");
        let moved = (0..4000).filter(|&i| ring.get_node(&format!("user:session:{}", i)).unwrap() != before[i]).count();
        assert!(moved > 400 && moved < 1300, "unexpected churn: {}", moved);

        /* Removing node-e restores 100% of original assignments */
        ring.remove_node("node-e");
        for i in 0..4000 {
            assert_eq!(ring.get_node(&format!("user:session:{}", i)).unwrap(), before[i]);
        }
    }
"""
    ref = r"""use std::collections::{BTreeMap, HashSet};

pub struct HashRing {
    vnodes: usize,
    nodes: HashSet<String>,
    ring: BTreeMap<u64, String>,
}

fn hash64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d049bb133111eb);
    h ^ (h >> 31)
}

impl HashRing {
    pub fn new(vnodes_per_node: usize) -> Self {
        Self { vnodes: vnodes_per_node.max(1), nodes: HashSet::new(), ring: BTreeMap::new() }
    }

    pub fn add_node(&mut self, node: &str) {
        if !self.nodes.insert(node.to_string()) { return; }
        for i in 0..self.vnodes {
            let h = hash64(format!("{}#{}", node, i).as_bytes());
            self.ring.insert(h, node.to_string());
        }
    }

    pub fn remove_node(&mut self, node: &str) {
        if !self.nodes.remove(node) { return; }
        self.ring.retain(|_, v| v != node);
    }

    pub fn get_node(&self, key: &str) -> Option<&str> {
        if self.ring.is_empty() { return None; }
        let h = hash64(key.as_bytes());
        self.ring.range(h..).next().or_else(|| self.ring.iter().next()).map(|(_, v)| v.as_str())
    }

    pub fn get_replicas(&self, key: &str, n: usize) -> Vec<&str> {
        let want = n.min(self.nodes.len());
        if want == 0 { return Vec::new(); }
        let h = hash64(key.as_bytes());
        let mut out = Vec::with_capacity(want);
        let mut seen = HashSet::with_capacity(want);
        for (_, v) in self.ring.range(h..).chain(self.ring.iter()) {
            let s = v.as_str();
            if seen.insert(s) {
                out.push(s);
                if out.len() == want { break; }
            }
        }
        out
    }
}
"""
    tasks.append({"id": "rs_consistent_hash", "kind": "rust", "domain": "distributed", "title": "Consistent Hash Ring with Virtual Nodes & Distinct Replicas", "prompt": _rs_prompt("Consistent Hash Ring with Virtual Nodes & Distinct Replicas", spec, sig), "harness_code": harness, "ref_code": ref})

    # 7. SQL 3-Valued-Logic WHERE Clause Parser & Evaluator
    sig = """use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum SqlVal {
    Null,
    Int(i64),
    Str(String),
    Bool(bool),
}

pub fn eval_where(expr: &str, row: &HashMap<String, SqlVal>) -> Result<bool, String>;"""
    spec = (
        "Implement a **SQL `WHERE` predicate parser & 3-valued-logic (`TRUE / FALSE / UNKNOWN`) evaluator** (`eval_where`):\n"
        "- Precedence (lowest to highest): `OR`, `AND`, `NOT`, comparisons (`=`, `!=`, `<`, `<=`, `>`, `>=`, `IS NULL`, `IS NOT NULL`), parentheses, atoms (column identifiers, integer literals, single-quoted strings `'...'`, `TRUE`/`FALSE`/`NULL`). Keywords are case-insensitive.\n"
        "- Strict **SQL 3-valued NULL logic**: any comparison (`=`, `!=`, `<`, etc.) involving `NULL` yields `UNKNOWN` (NOT false!). `NOT UNKNOWN = UNKNOWN`, `TRUE OR UNKNOWN = TRUE`, `FALSE AND UNKNOWN = FALSE`, `TRUE AND UNKNOWN = UNKNOWN`. At the top level, `eval_where` returns `true` iff the final 3VL result is `TRUE`.\n"
        "- Missing column names in `row` evaluate to `SqlVal::Null`. Return `Err(...)` on syntax errors."
    )
    harness = r"""
    #[test]
    fn test_sql_3vl() {
        let mut row = HashMap::new();
        row.insert("age".into(), SqlVal::Int(30));
        row.insert("name".into(), SqlVal::Str("Alice".into()));
        row.insert("dept".into(), SqlVal::Null);

        assert_eq!(eval_where("age >= 18 AND name = 'Alice'", &row).unwrap(), true);
        assert_eq!(eval_where("age < 18 OR name = 'Alice'", &row).unwrap(), true);
        /* Classic SQL 3VL traps! */
        assert_eq!(eval_where("dept = 'Eng'", &row).unwrap(), false);
        assert_eq!(eval_where("NOT (dept = 'Eng')", &row).unwrap(), false); // NOT UNKNOWN = UNKNOWN -> false!
        assert_eq!(eval_where("dept = 'Eng' OR age = 30", &row).unwrap(), true); // UNKNOWN OR TRUE = TRUE!
        assert_eq!(eval_where("NOT (dept = 'Eng' AND age = 10)", &row).unwrap(), true); // NOT (UNKNOWN AND FALSE) = NOT FALSE = TRUE!
        assert_eq!(eval_where("dept IS NULL AND missing_col IS NULL", &row).unwrap(), true);
        assert_eq!(eval_where("name IS NOT NULL AND NOT (age != 30)", &row).unwrap(), true);

        assert!(eval_where("age ==", &row).is_err());
        assert!(eval_where("(age > 10", &row).is_err());
    }
"""
    ref = r"""use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum SqlVal {
    Null,
    Int(i64),
    Str(String),
    Bool(bool),
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Int(i64),
    Str(String),
    LParen, RParen,
    Eq, Ne, Lt, Le, Gt, Ge,
}

#[derive(Clone, Copy, PartialEq)]
enum Tri { True, False, Unknown }

impl Tri {
    fn not(self) -> Self { match self { Tri::True => Tri::False, Tri::False => Tri::True, Tri::Unknown => Tri::Unknown } }
    fn and(self, o: Self) -> Self {
        match (self, o) {
            (Tri::False, _) | (_, Tri::False) => Tri::False,
            (Tri::True, Tri::True) => Tri::True,
            _ => Tri::Unknown,
        }
    }
    fn or(self, o: Self) -> Self {
        match (self, o) {
            (Tri::True, _) | (_, Tri::True) => Tri::True,
            (Tri::False, Tri::False) => Tri::False,
            _ => Tri::Unknown,
        }
    }
}

fn tokenize(s: &str) -> Result<Vec<Tok>, String> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        match b[i] {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            b'(' => { out.push(Tok::LParen); i += 1; }
            b')' => { out.push(Tok::RParen); i += 1; }
            b'=' => {
                if i + 1 < b.len() && b[i + 1] == b'=' { return Err("use = not ==".into()); }
                out.push(Tok::Eq); i += 1;
            }
            b'!' => {
                if i + 1 < b.len() && b[i + 1] == b'=' { out.push(Tok::Ne); i += 2; }
                else { return Err("bad !".into()); }
            }
            b'<' => {
                if i + 1 < b.len() && b[i + 1] == b'=' { out.push(Tok::Le); i += 2; }
                else if i + 1 < b.len() && b[i + 1] == b'>' { out.push(Tok::Ne); i += 2; }
                else { out.push(Tok::Lt); i += 1; }
            }
            b'>' => {
                if i + 1 < b.len() && b[i + 1] == b'=' { out.push(Tok::Ge); i += 2; }
                else { out.push(Tok::Gt); i += 1; }
            }
            b'\'' => {
                i += 1;
                let mut st = String::new();
                let mut closed = false;
                while i < b.len() {
                    if b[i] == b'\'' { i += 1; closed = true; break; }
                    st.push(b[i] as char);
                    i += 1;
                }
                if !closed { return Err("unclosed str".into()); }
                out.push(Tok::Str(st));
            }
            b'-' | b'0'..=b'9' => {
                let st = i;
                if b[i] == b'-' { i += 1; }
                if i >= b.len() || !b[i].is_ascii_digit() { return Err("bad int".into()); }
                while i < b.len() && b[i].is_ascii_digit() { i += 1; }
                let v: i64 = s[st..i].parse().map_err(|_| "int overflow")?;
                out.push(Tok::Int(v));
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let st = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
                out.push(Tok::Ident(s[st..i].to_string()));
            }
            _ => return Err("bad char".into()),
        }
    }
    Ok(out)
}

struct P<'a> { toks: Vec<Tok>, i: usize, row: &'a HashMap<String, SqlVal> }

impl<'a> P<'a> {
    fn is_kw(&self, kw: &str) -> bool {
        matches!(self.toks.get(self.i), Some(Tok::Ident(s)) if s.eq_ignore_ascii_case(kw))
    }
    fn parse_or(&mut self) -> Result<Tri, String> {
        let mut lhs = self.parse_and()?;
        while self.is_kw("OR") { self.i += 1; lhs = lhs.or(self.parse_and()?); }
        Ok(lhs)
    }
    fn parse_and(&mut self) -> Result<Tri, String> {
        let mut lhs = self.parse_not()?;
        while self.is_kw("AND") { self.i += 1; lhs = lhs.and(self.parse_not()?); }
        Ok(lhs)
    }
    fn parse_not(&mut self) -> Result<Tri, String> {
        if self.is_kw("NOT") { self.i += 1; Ok(self.parse_not()?.not()) } else { self.parse_pred() }
    }
    fn parse_val(&mut self) -> Result<SqlVal, String> {
        match self.toks.get(self.i).cloned().ok_or("eof")? {
            Tok::Int(v) => { self.i += 1; Ok(SqlVal::Int(v)) }
            Tok::Str(s) => { self.i += 1; Ok(SqlVal::Str(s)) }
            Tok::Ident(s) => {
                self.i += 1;
                if s.eq_ignore_ascii_case("NULL") { Ok(SqlVal::Null) }
                else if s.eq_ignore_ascii_case("TRUE") { Ok(SqlVal::Bool(true)) }
                else if s.eq_ignore_ascii_case("FALSE") { Ok(SqlVal::Bool(false)) }
                else { Ok(self.row.get(&s).cloned().unwrap_or(SqlVal::Null)) }
            }
            _ => Err("expected value".into()),
        }
    }
    fn parse_pred(&mut self) -> Result<Tri, String> {
        if matches!(self.toks.get(self.i), Some(Tok::LParen)) {
            self.i += 1;
            let v = self.parse_or()?;
            if !matches!(self.toks.get(self.i), Some(Tok::RParen)) { return Err("unclosed (".into()); }
            self.i += 1;
            return Ok(v);
        }
        let lhs = self.parse_val()?;
        if self.is_kw("IS") {
            self.i += 1;
            let neg = if self.is_kw("NOT") { self.i += 1; true } else { false };
            if !self.is_kw("NULL") { return Err("expected NULL".into()); }
            self.i += 1;
            let is_n = matches!(lhs, SqlVal::Null);
            return Ok(if is_n ^ neg { Tri::True } else { Tri::False });
        }
        if let Some(op @ (Tok::Eq | Tok::Ne | Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge)) = self.toks.get(self.i).cloned() {
            self.i += 1;
            let rhs = self.parse_val()?;
            if matches!(lhs, SqlVal::Null) || matches!(rhs, SqlVal::Null) { return Ok(Tri::Unknown); }
            let ord = match (&lhs, &rhs) {
                (SqlVal::Int(a), SqlVal::Int(b)) => a.cmp(b),
                (SqlVal::Str(a), SqlVal::Str(b)) => a.cmp(b),
                (SqlVal::Bool(a), SqlVal::Bool(b)) => a.cmp(b),
                _ => return Err("type mismatch".into()),
            };
            let ok = match op {
                Tok::Eq => ord.is_eq(),
                Tok::Ne => ord.is_ne(),
                Tok::Lt => ord.is_lt(),
                Tok::Le => ord.is_le(),
                Tok::Gt => ord.is_gt(),
                Tok::Ge => ord.is_ge(),
                _ => unreachable!(),
            };
            return Ok(if ok { Tri::True } else { Tri::False });
        }
        match lhs {
            SqlVal::Bool(true) => Ok(Tri::True),
            SqlVal::Bool(false) => Ok(Tri::False),
            SqlVal::Null => Ok(Tri::Unknown),
            _ => Err("non-bool pred".into()),
        }
    }
}

pub fn eval_where(expr: &str, row: &HashMap<String, SqlVal>) -> Result<bool, String> {
    let toks = tokenize(expr)?;
    let mut p = P { toks, i: 0, row };
    let v = p.parse_or()?;
    if p.i != p.toks.len() { return Err("trailing".into()); }
    Ok(v == Tri::True)
}
"""
    tasks.append({"id": "rs_sql_where_eval", "kind": "rust", "domain": "parsers", "title": "SQL 3-Valued-Logic WHERE Evaluator", "prompt": _rs_prompt("SQL 3-Valued-Logic WHERE Evaluator", spec, sig), "harness_code": harness, "ref_code": ref})

    # 8. Pure-Rust Hardened LZ4 Block Codec
    sig = """pub fn lz4_compress_block(input: &[u8]) -> Vec<u8>;
pub fn lz4_decompress_block(input: &[u8], max_output: usize) -> Result<Vec<u8>, String>;"""
    spec = (
        "Implement a pure-Rust **LZ4 block compressor and hardened decompressor**:\n"
        "- Follow the standard LZ4 block format (token byte `[lit_len:4 | match_len-4:4]`, extended `0xFF` lengths, 2-byte little-endian match offset `>= 1`, minimum match length 4, overlapping match copy byte-by-byte when `offset < match_len`).\n"
        "- `lz4_decompress_block(input, max_output)`: strictly bounds-check EVERY read, offset (`offset == 0 || offset > out.len()`), and `max_output` cap — return `Err(...)` cleanly on truncated/corrupt/bomb streams (never panic!).\n"
        "- Must compress repetitive text by `< 0.4×` and round-trip arbitrary binary payloads losslessly."
    )
    harness = r"""
    #[test]
    fn test_lz4_block() {
        for data in [
            vec![],
            b"a".to_vec(),
            b"short string".to_vec(),
            b"ABCD".repeat(1000),
            vec![0x42u8; 5000],
        ] {
            let c = lz4_compress_block(&data);
            if data.len() >= 4000 { assert!(c.len() < data.len() / 3); }
            let d = lz4_decompress_block(&c, data.len() + 16).unwrap();
            assert_eq!(d, data);
        }
        /* Mixed random + repeated chunks */
        let mut mixed = Vec::new();
        let mut rs = 0x9988776655443322u64;
        for i in 0..500 {
            if i % 3 == 0 { mixed.extend_from_slice(b"the quick brown fox jumps over the lazy dog! "); }
            else { rs = rs.wrapping_mul(6364136223846793005).wrapping_add(1); mixed.extend_from_slice(&rs.to_le_bytes()); }
        }
        let c = lz4_compress_block(&mixed);
        assert_eq!(lz4_decompress_block(&c, mixed.len() + 100).unwrap(), mixed);

        /* Adversarial / corrupt streams must return Err, never panic */
        assert!(lz4_decompress_block(&[0x00, 0x00, 0x00], 1024).is_err()); // offset 0
        assert!(lz4_decompress_block(&[0x10, b'a', 0x05, 0x00], 1024).is_err()); // offset > out.len()
        assert!(lz4_decompress_block(&[0xF0, 0xFF], 1024).is_err()); // truncated ext len
        let bomb = lz4_compress_block(&vec![b'X'; 4000]);
        assert!(lz4_decompress_block(&bomb, 100).is_err()); // max_output guard
    }
"""
    ref = r"""pub fn lz4_compress_block(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let n = src.len();
    if n == 0 { return out; }
    let mut table = [usize::MAX; 4096];
    let hash4 = |p: &[u8]| -> usize {
        let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
        ((v.wrapping_mul(2654435761)) >> 20) as usize
    };
    let mut anchor = 0usize;
    let mut i = 0usize;
    while i + 4 <= n {
        let h = hash4(&src[i..i + 4]);
        let cand = table[h];
        table[h] = i;
        if cand != usize::MAX && i - cand <= 65535 && src[cand..cand + 4] == src[i..i + 4] {
            let mut mlen = 4usize;
            while i + mlen < n && src[cand + mlen] == src[i + mlen] { mlen += 1; }
            let lit_len = i - anchor;
            let tok_lit = lit_len.min(15) as u8;
            let tok_mat = (mlen - 4).min(15) as u8;
            out.push((tok_lit << 4) | tok_mat);
            if lit_len >= 15 {
                let mut rem = lit_len - 15;
                while rem >= 255 { out.push(255); rem -= 255; }
                out.push(rem as u8);
            }
            out.extend_from_slice(&src[anchor..i]);
            let off = (i - cand) as u16;
            out.extend_from_slice(&off.to_le_bytes());
            if mlen - 4 >= 15 {
                let mut rem = (mlen - 4) - 15;
                while rem >= 255 { out.push(255); rem -= 255; }
                out.push(rem as u8);
            }
            i += mlen;
            anchor = i;
        } else {
            i += 1;
        }
    }
    let lit_len = n - anchor;
    let tok_lit = lit_len.min(15) as u8;
    out.push(tok_lit << 4);
    if lit_len >= 15 {
        let mut rem = lit_len - 15;
        while rem >= 255 { out.push(255); rem -= 255; }
        out.push(rem as u8);
    }
    out.extend_from_slice(&src[anchor..n]);
    out
}

pub fn lz4_decompress_block(src: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < src.len() {
        let tok = src[i];
        i += 1;
        let mut lit_len = (tok >> 4) as usize;
        if lit_len == 15 {
            loop {
                if i >= src.len() { return Err("truncated lit len".into()); }
                let b = src[i] as usize; i += 1;
                lit_len = lit_len.checked_add(b).ok_or("overflow")?;
                if b != 255 { break; }
            }
        }
        if i + lit_len > src.len() { return Err("truncated literals".into()); }
        if out.len() + lit_len > max_output { return Err("max_output exceeded".into()); }
        out.extend_from_slice(&src[i..i + lit_len]);
        i += lit_len;
        if i == src.len() { break; }
        if i + 2 > src.len() { return Err("truncated offset".into()); }
        let off = u16::from_le_bytes([src[i], src[i + 1]]) as usize;
        i += 2;
        if off == 0 || off > out.len() { return Err("invalid offset".into()); }
        let mut mlen = ((tok & 0x0F) as usize) + 4;
        if (tok & 0x0F) == 15 {
            loop {
                if i >= src.len() { return Err("truncated match len".into()); }
                let b = src[i] as usize; i += 1;
                mlen = mlen.checked_add(b).ok_or("overflow")?;
                if b != 255 { break; }
            }
        }
        if out.len() + mlen > max_output { return Err("max_output exceeded".into()); }
        for _ in 0..mlen {
            let b = out[out.len() - off];
            out.push(b);
        }
    }
    Ok(out)
}
"""
    tasks.append({"id": "rs_lz4_block", "kind": "rust", "domain": "codecs", "title": "Pure-Rust Hardened LZ4 Block Compressor & Decompressor", "prompt": _rs_prompt("Pure-Rust Hardened LZ4 Block Compressor & Decompressor", spec, sig), "harness_code": harness, "ref_code": ref})

    # 9. DAG Critical-Path & Slack Scheduler
    sig = """#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskTiming {
    pub earliest_start: u64,
    pub earliest_finish: u64,
    pub latest_start: u64,
    pub slack: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduleResult {
    pub makespan: u64,
    pub timings: Vec<TaskTiming>,
}

/* durations[i] = duration of task i; deps = list of (prereq, task) meaning prereq must finish before task starts.
 * Return Err if any dependency index is out of bounds or if the graph contains a cycle. */
pub fn critical_path_schedule(durations: &[u64], deps: &[(usize, usize)]) -> Result<ScheduleResult, String>;"""
    spec = (
        "Implement a **DAG Critical-Path Method (CPM) Scheduler** (`critical_path_schedule`):\n"
        "- Validate all edges `(u, v)` (`u < n && v < n`) and detect cycles via Kahn's topological sort (`Err` on cycle or self-loop).\n"
        "- Forward pass: `earliest_start[v] = max(earliest_finish[u])` over predecessors `u`, `earliest_finish[v] = earliest_start[v] + durations[v]`, `makespan = max(earliest_finish)`.\n"
        "- Backward pass: `latest_finish[u] = min(latest_start[v])` over successors `v` (or `makespan` if sink), `latest_start[u] = latest_finish[u] - durations[u]`, `slack[u] = latest_start[u] - earliest_start[u]`."
    )
    harness = r"""
    #[test]
    fn test_cpm_dag() {
        /* 0(3) -> 1(4) -> 3(2) = 9 (critical)
         * 0(3) -> 2(1) -> 3(2) = 6 (slack 3 on task 2) */
        let res = critical_path_schedule(&[3, 4, 1, 2], &[(0, 1), (0, 2), (1, 3), (2, 3)]).unwrap();
        assert_eq!(res.makespan, 9);
        assert_eq!(res.timings[0], TaskTiming { earliest_start: 0, earliest_finish: 3, latest_start: 0, slack: 0 });
        assert_eq!(res.timings[1], TaskTiming { earliest_start: 3, earliest_finish: 7, latest_start: 3, slack: 0 });
        assert_eq!(res.timings[2], TaskTiming { earliest_start: 3, earliest_finish: 4, latest_start: 6, slack: 3 });
        assert_eq!(res.timings[3], TaskTiming { earliest_start: 7, earliest_finish: 9, latest_start: 7, slack: 0 });

        assert_eq!(critical_path_schedule(&[], &[]).unwrap().makespan, 0);
        assert!(critical_path_schedule(&[1, 2], &[(0, 1), (1, 0)]).is_err());
        assert!(critical_path_schedule(&[1], &[(0, 0)]).is_err());
        assert!(critical_path_schedule(&[1], &[(0, 5)]).is_err());
    }
"""
    ref = r"""use std::collections::VecDeque;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskTiming {
    pub earliest_start: u64,
    pub earliest_finish: u64,
    pub latest_start: u64,
    pub slack: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduleResult {
    pub makespan: u64,
    pub timings: Vec<TaskTiming>,
}

pub fn critical_path_schedule(durations: &[u64], deps: &[(usize, usize)]) -> Result<ScheduleResult, String> {
    let n = durations.len();
    let mut adj = vec![Vec::<usize>::new(); n];
    let mut indeg = vec![0usize; n];
    for &(u, v) in deps {
        if u >= n || v >= n { return Err("out of bounds".into()); }
        adj[u].push(v);
        indeg[v] += 1;
    }
    let mut q = VecDeque::new();
    for i in 0..n { if indeg[i] == 0 { q.push_back(i); } }
    let mut topo = Vec::with_capacity(n);
    while let Some(u) = q.pop_front() {
        topo.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 { q.push_back(v); }
        }
    }
    if topo.len() != n { return Err("cycle detected".into()); }
    let mut es = vec![0u64; n];
    let mut ef = vec![0u64; n];
    for &u in &topo {
        ef[u] = es[u] + durations[u];
        for &v in &adj[u] {
            if ef[u] > es[v] { es[v] = ef[u]; }
        }
    }
    let makespan = ef.iter().copied().max().unwrap_or(0);
    let mut ls = vec![0u64; n];
    for &u in topo.iter().rev() {
        let lf = adj[u].iter().map(|&v| ls[v]).min().unwrap_or(makespan);
        ls[u] = lf - durations[u];
    }
    let timings = (0..n).map(|i| TaskTiming {
        earliest_start: es[i],
        earliest_finish: ef[i],
        latest_start: ls[i],
        slack: ls[i] - es[i],
    }).collect();
    Ok(ScheduleResult { makespan, timings })
}
"""
    tasks.append({"id": "rs_cpm_scheduler", "kind": "rust", "domain": "graphs", "title": "DAG Critical-Path & Slack Scheduler", "prompt": _rs_prompt("DAG Critical-Path & Slack Scheduler", spec, sig), "harness_code": harness, "ref_code": ref})

    # 10. SemVer 2.0.0 Parser & Caret/Tilde Constraint Solver
    sig = """#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Vec<String>,   /* dot-separated prerelease identifiers, empty if stable */
    pub build: Vec<String>, /* dot-separated build metadata, ignored in ordering */
}

impl Ord for SemVer { /* SemVer 2.0.0 precedence */ }
impl PartialOrd for SemVer { /* ... */ }

pub fn parse_semver(s: &str) -> Result<SemVer, String>;
/* Evaluate comma-separated constraints: "=1.2.3", ">=1.0.0", "<2.0.0", "^1.2.3", "~1.2.3" */
pub fn matches_req(v: &SemVer, req: &str) -> Result<bool, String>;"""
    spec = (
        "Implement a strict **SemVer 2.0.0** parser, total ordering (`Ord`), and Cargo-style requirement matcher (`matches_req`):\n"
        "- Reject leading zeros on numeric major/minor/patch or numeric prerelease identifiers.\n"
        "- SemVer 2.0.0 ordering: stable > prerelease; prerelease compares dot-separated parts left-to-right (numeric < alphanumeric, numeric compared as integers, shorter tuple < longer tuple); build metadata (`+...`) is IGNORED in `Ord`/`Eq` comparison!\n"
        "- `^M.m.p`: Cargo caret semantics (`^1.2.3` = `>=1.2.3, <2.0.0`; `^0.2.3` = `>=0.2.3, <0.3.0`; `^0.0.3` = `>=0.0.3, <0.0.4`).\n"
        "- `~M.m.p`: `>=M.m.p, <M.(m+1).0`. Comma-separated requirements are ANDed together."
    )
    harness = r"""
    #[test]
    fn test_semver_200() {
        let ordered = [
            "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta",
            "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11",
            "1.0.0-rc.1", "1.0.0", "1.0.1", "1.1.0", "2.0.0",
        ];
        let parsed: Vec<SemVer> = ordered.iter().map(|s| parse_semver(s).unwrap()).collect();
        for w in parsed.windows(2) { assert!(w[0] < w[1], "{:?} not < {:?}", w[0], w[1]); }
        /* Build metadata ignored in ordering */
        assert_eq!(parse_semver("1.0.0+build.1").unwrap().cmp(&parse_semver("1.0.0+build.99").unwrap()), std::cmp::Ordering::Equal);

        assert!(parse_semver("01.0.0").is_err());
        assert!(parse_semver("1.0").is_err());
        assert!(parse_semver("1.0.0-01").is_err());

        let v = |s| parse_semver(s).unwrap();
        assert!(matches_req(&v("1.9.9"), "^1.2.3").unwrap());
        assert!(!matches_req(&v("2.0.0"), "^1.2.3").unwrap());
        assert!(matches_req(&v("0.2.9"), "^0.2.3").unwrap());
        assert!(!matches_req(&v("0.3.0"), "^0.2.3").unwrap());
        assert!(matches_req(&v("0.0.3"), "^0.0.3").unwrap());
        assert!(!matches_req(&v("0.0.4"), "^0.0.3").unwrap());
        assert!(matches_req(&v("1.2.9"), "~1.2.3").unwrap());
        assert!(!matches_req(&v("1.3.0"), "~1.2.3").unwrap());
        assert!(matches_req(&v("1.5.0"), ">=1.2.0, <2.0.0").unwrap());
        assert!(!matches_req(&v("2.0.0"), ">=1.2.0, <2.0.0").unwrap());
    }
"""
    ref = r"""use std::cmp::Ordering;

#[derive(Debug, Clone)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Vec<String>,
    pub build: Vec<String>,
}

impl PartialEq for SemVer {
    fn eq(&self, other: &Self) -> bool { self.cmp(other) == Ordering::Equal }
}
impl Eq for SemVer {}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch).cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (self.pre.is_empty(), other.pre.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => {
                    for (a, b) in self.pre.iter().zip(other.pre.iter()) {
                        let an = a.parse::<u64>();
                        let bn = b.parse::<u64>();
                        let c = match (an, bn) {
                            (Ok(x), Ok(y)) => x.cmp(&y),
                            (Ok(_), Err(_)) => Ordering::Less,
                            (Err(_), Ok(_)) => Ordering::Greater,
                            (Err(_), Err(_)) => a.cmp(b),
                        };
                        if c != Ordering::Equal { return c; }
                    }
                    self.pre.len().cmp(&other.pre.len())
                }
            })
    }
}

fn parse_u64_strict(s: &str) -> Result<u64, String> {
    if s.is_empty() || (s.len() > 1 && s.starts_with('0')) || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err("bad num".into());
    }
    s.parse().map_err(|_| "overflow".into())
}

pub fn parse_semver(s: &str) -> Result<SemVer, String> {
    let (rest, build) = match s.split_once('+') {
        Some((a, b)) => {
            if b.is_empty() { return Err("empty build".into()); }
            let parts: Vec<String> = b.split('.').map(|x| x.to_string()).collect();
            if parts.iter().any(|x| x.is_empty() || !x.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-')) {
                return Err("bad build".into());
            }
            (a, parts)
        }
        None => (s, Vec::new()),
    };
    let (core, pre) = match rest.split_once('-') {
        Some((a, b)) => {
            if b.is_empty() { return Err("empty pre".into()); }
            let parts: Vec<String> = b.split('.').map(|x| x.to_string()).collect();
            for p in &parts {
                if p.is_empty() || !p.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-') {
                    return Err("bad pre".into());
                }
                if p.bytes().all(|c| c.is_ascii_digit()) && p.len() > 1 && p.starts_with('0') {
                    return Err("leading zero in pre".into());
                }
            }
            (a, parts)
        }
        None => (rest, Vec::new()),
    };
    let nums: Vec<&str> = core.split('.').collect();
    if nums.len() != 3 { return Err("need 3 parts".into()); }
    Ok(SemVer {
        major: parse_u64_strict(nums[0])?,
        minor: parse_u64_strict(nums[1])?,
        patch: parse_u64_strict(nums[2])?,
        pre,
        build,
    })
}

pub fn matches_req(v: &SemVer, req: &str) -> Result<bool, String> {
    for part in req.split(',') {
        let p = part.trim();
        if p.is_empty() { continue; }
        let ok = if let Some(s) = p.strip_prefix(">=") {
            v >= &parse_semver(s.trim())?
        } else if let Some(s) = p.strip_prefix("<=") {
            v <= &parse_semver(s.trim())?
        } else if let Some(s) = p.strip_prefix('>') {
            v > &parse_semver(s.trim())?
        } else if let Some(s) = p.strip_prefix('<') {
            v < &parse_semver(s.trim())?
        } else if let Some(s) = p.strip_prefix('=') {
            v == &parse_semver(s.trim())?
        } else if let Some(s) = p.strip_prefix('^') {
            let b = parse_semver(s.trim())?;
            let upper = if b.major > 0 {
                SemVer { major: b.major + 1, minor: 0, patch: 0, pre: vec![], build: vec![] }
            } else if b.minor > 0 {
                SemVer { major: 0, minor: b.minor + 1, patch: 0, pre: vec![], build: vec![] }
            } else {
                SemVer { major: 0, minor: 0, patch: b.patch + 1, pre: vec![], build: vec![] }
            };
            v >= &b && v < &upper
        } else if let Some(s) = p.strip_prefix('~') {
            let b = parse_semver(s.trim())?;
            let upper = SemVer { major: b.major, minor: b.minor + 1, patch: 0, pre: vec![], build: vec![] };
            v >= &b && v < &upper
        } else {
            v == &parse_semver(p)?
        };
        if !ok { return Ok(false); }
    }
    Ok(true)
}
"""
    tasks.append({"id": "rs_semver_resolver", "kind": "rust", "domain": "systems", "title": "SemVer 2.0.0 Parser, Ordering & Requirement Matcher", "prompt": _rs_prompt("SemVer 2.0.0 Parser, Ordering & Requirement Matcher", spec, sig), "harness_code": harness, "ref_code": ref})

    # 11. Merkle Tree with Inclusion Proof & Tamper Verification
    sig = """pub struct MerkleTree { /* ... */ }

impl MerkleTree {
    pub fn from_leaves(leaves: &[&[u8]]) -> Self;
    pub fn root(&self) -> Option<[u8; 32]>;
    /* Proof elements: (sibling_hash, sibling_is_right) */
    pub fn proof(&self, index: usize) -> Option<Vec<([u8; 32], bool)>>;
    pub fn verify(root: [u8; 32], leaf: &[u8], proof: &[([u8; 32], bool)]) -> bool;
}"""
    spec = (
        "Implement a cryptographic binary **Merkle Tree** with domain-separated leaf/internal hashing (`0x00 || leaf` vs `0x01 || left || right` — prevents second-preimage attacks!), odd-node duplication, and O(log N) inclusion proofs:\n"
        "- Implement a deterministic 256-bit hash (e.g., standard SHA-256) with zero external crates.\n"
        "- Handle 0 leaves (`root() == None`), 1 leaf, odd leaf counts (`3, 5, 7, 13`), and out-of-bounds `index` (`proof() == None`).\n"
        "- `verify(root, leaf, proof)` must accept all valid proofs and reject any tampered leaf, swapped sibling side, or truncated proof."
    )
    harness = r"""
    #[test]
    fn test_merkle_proofs() {
        let empty = MerkleTree::from_leaves(&[]);
        assert_eq!(empty.root(), None);
        assert_eq!(empty.proof(0), None);

        for n in [1usize, 2, 3, 5, 7, 8, 13] {
            let owned: Vec<Vec<u8>> = (0..n).map(|i| format!("tx-payload-{}", i).into_bytes()).collect();
            let refs: Vec<&[u8]> = owned.iter().map(|v| v.as_slice()).collect();
            let tree = MerkleTree::from_leaves(&refs);
            let root = tree.root().unwrap();
            assert_eq!(tree.proof(n), None);
            for i in 0..n {
                let prf = tree.proof(i).unwrap();
                assert!(MerkleTree::verify(root, refs[i], &prf));
                /* Tamper leaf */
                assert!(!MerkleTree::verify(root, b"tampered", &prf));
                /* Tamper proof direction */
                if !prf.is_empty() {
                    let mut bad = prf.clone();
                    bad[0].1 = !bad[0].1;
                    if bad[0].0 != MerkleTree::from_leaves(&[refs[i]]).root().unwrap() {
                        assert!(!MerkleTree::verify(root, refs[i], &bad));
                    }
                }
            }
        }
    }
"""
    ref = r"""const K: [u32; 64] = [
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
];

fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64) * 8;
    msg.push(0x80);
    while (msg.len() % 64) != 56 { msg.push(0); }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for blk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 { w[i] = u32::from_be_bytes([blk[4*i], blk[4*i+1], blk[4*i+2], blk[4*i+3]]); }
        for i in 16..64 {
            let s0 = w[i-15].rotate_right(7) ^ w[i-15].rotate_right(18) ^ (w[i-15] >> 3);
            let s1 = w[i-2].rotate_right(17) ^ w[i-2].rotate_right(19) ^ (w[i-2] >> 10);
            w[i] = w[i-16].wrapping_add(s0).wrapping_add(w[i-7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1); d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        let add = [a, b, c, d, e, f, g, hh];
        for i in 0..8 { h[i] = h[i].wrapping_add(add[i]); }
    }
    let mut out = [0u8; 32];
    for i in 0..8 { out[4*i..4*i+4].copy_from_slice(&h[i].to_be_bytes()); }
    out
}

fn hash_leaf(leaf: &[u8]) -> [u8; 32] {
    let mut v = Vec::with_capacity(1 + leaf.len());
    v.push(0x00);
    v.extend_from_slice(leaf);
    sha256(&v)
}

fn hash_node(l: [u8; 32], r: [u8; 32]) -> [u8; 32] {
    let mut v = [0u8; 65];
    v[0] = 0x01;
    v[1..33].copy_from_slice(&l);
    v[33..65].copy_from_slice(&r);
    sha256(&v)
}

pub struct MerkleTree {
    levels: Vec<Vec<[u8; 32]>>,
}

impl MerkleTree {
    pub fn from_leaves(leaves: &[&[u8]]) -> Self {
        if leaves.is_empty() { return Self { levels: Vec::new() }; }
        let mut cur: Vec<[u8; 32]> = leaves.iter().map(|l| hash_leaf(l)).collect();
        let mut levels = vec![cur.clone()];
        while cur.len() > 1 {
            let mut nxt = Vec::with_capacity((cur.len() + 1) / 2);
            for pair in cur.chunks(2) {
                let l = pair[0];
                let r = if pair.len() == 2 { pair[1] } else { pair[0] };
                nxt.push(hash_node(l, r));
            }
            levels.push(nxt.clone());
            cur = nxt;
        }
        Self { levels }
    }

    pub fn root(&self) -> Option<[u8; 32]> { self.levels.last().and_then(|l| l.first().copied()) }

    pub fn proof(&self, mut index: usize) -> Option<Vec<([u8; 32], bool)>> {
        if self.levels.is_empty() || index >= self.levels[0].len() { return None; }
        let mut prf = Vec::new();
        for lvl in &self.levels[..self.levels.len() - 1] {
            let is_left = index % 2 == 0;
            let sib_idx = if is_left { (index + 1).min(lvl.len() - 1) } else { index - 1 };
            prf.push((lvl[sib_idx], is_left));
            index /= 2;
        }
        Some(prf)
    }

    pub fn verify(root: [u8; 32], leaf: &[u8], proof: &[([u8; 32], bool)]) -> bool {
        let mut cur = hash_leaf(leaf);
        for &(sib, sib_is_right) in proof {
            cur = if sib_is_right { hash_node(cur, sib) } else { hash_node(sib, cur) };
        }
        cur == root
    }
}
"""
    tasks.append({"id": "rs_merkle_proof", "kind": "rust", "domain": "crypto", "title": "Domain-Separated SHA-256 Merkle Tree & Proofs", "prompt": _rs_prompt("Domain-Separated SHA-256 Merkle Tree & Proofs", spec, sig), "harness_code": harness, "ref_code": ref})

    # 12. Weighted Graph Dijkstra with Exact Path Reconstruction
    sig = """pub fn shortest_path(n: usize, edges: &[(usize, usize, u64)], src: usize, dst: usize) -> Option<(u64, Vec<usize>)>;"""
    spec = (
        "Implement **Dijkstra's Shortest Path** with exact path reconstruction (`shortest_path`):\n"
        "- Directed graph on vertices `0..n-1` with non-negative `u64` edge weights (may include 0-weight edges, parallel edges, and self-loops!).\n"
        "- Return `Some((total_cost, path))` where `path[0] == src`, `path.last() == Some(&dst)`, and the sum of edge weights along `path` equals `total_cost` (handle `src == dst` → `Some((0, vec![src]))`, unreachable or out-of-bounds → `None`).\n"
        "- Use saturating/checked `u64` addition so large weights never overflow."
    )
    harness = r"""
    #[test]
    fn test_dijkstra_oracle() {
        assert_eq!(shortest_path(3, &[], 1, 1), Some((0, vec![1])));
        assert_eq!(shortest_path(3, &[], 0, 2), None);
        assert_eq!(shortest_path(3, &[(0, 1, 5)], 0, 9), None);

        let mut rs = 0x1122334455667788u64;
        let mut rnd = || { rs = rs.wrapping_mul(6364136223846793005).wrapping_add(1); rs };
        for _ in 0..40 {
            let n = 20usize;
            let mut edges = Vec::new();
            for _ in 0..70 {
                let u = (rnd() % n as u64) as usize;
                let v = (rnd() % n as u64) as usize;
                let w = rnd() % 20; // includes 0-weight edges
                edges.push((u, v, w));
            }
            /* Bellman-Ford reference */
            let mut dist = vec![u64::MAX; n];
            dist[0] = 0;
            for _ in 0..n {
                for &(u, v, w) in &edges {
                    if dist[u] != u64::MAX && dist[u] + w < dist[v] { dist[v] = dist[u] + w; }
                }
            }
            let got = shortest_path(n, &edges, 0, n - 1);
            if dist[n - 1] == u64::MAX {
                assert_eq!(got, None);
            } else {
                let (cost, path) = got.unwrap();
                assert_eq!(cost, dist[n - 1]);
                assert_eq!(path[0], 0);
                assert_eq!(*path.last().unwrap(), n - 1);
                let mut sum = 0u64;
                for w in path.windows(2) {
                    let best_e = edges.iter().filter(|&&(u, v, _)| u == w[0] && v == w[1]).map(|&(_, _, c)| c).min().unwrap();
                    sum += best_e;
                }
                assert_eq!(sum, cost);
            }
        }
    }
"""
    ref = r"""use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub fn shortest_path(n: usize, edges: &[(usize, usize, u64)], src: usize, dst: usize) -> Option<(u64, Vec<usize>)> {
    if src >= n || dst >= n { return None; }
    if src == dst { return Some((0, vec![src])); }
    let mut adj = vec![Vec::<(usize, u64)>::new(); n];
    for &(u, v, w) in edges {
        if u < n && v < n { adj[u].push((v, w)); }
    }
    let mut dist = vec![u64::MAX; n];
    let mut parent = vec![usize::MAX; n];
    let mut heap = BinaryHeap::new();
    dist[src] = 0;
    heap.push(Reverse((0u64, src)));
    while let Some(Reverse((d, u))) = heap.pop() {
        if d > dist[u] { continue; }
        if u == dst { break; }
        for &(v, w) in &adj[u] {
            if let Some(nd) = d.checked_add(w) {
                if nd < dist[v] {
                    dist[v] = nd;
                    parent[v] = u;
                    heap.push(Reverse((nd, v)));
                }
            }
        }
    }
    if dist[dst] == u64::MAX { return None; }
    let mut path = Vec::new();
    let mut cur = dst;
    while cur != usize::MAX {
        path.push(cur);
        if cur == src { break; }
        cur = parent[cur];
    }
    path.reverse();
    Some((dist[dst], path))
}
"""
    tasks.append({"id": "rs_dijkstra_path", "kind": "rust", "domain": "graphs", "title": "Dijkstra Shortest Path with Overflow-Safe Reconstruction", "prompt": _rs_prompt("Dijkstra Shortest Path with Overflow-Safe Reconstruction", spec, sig), "harness_code": harness, "ref_code": ref})

    return tasks
