// Nonogram solver: exact line solving (forward/backward DP over block placements), queue-driven propagation to a
// fixed point, then depth-first search with probing-based branching. Every limit is counted in work units (line
// solves), never in wall-clock time, so two runs on the same input write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0;
const FIL = 1;
const EMP = 2;

interface Puzzle {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const head = lines[0].trim().split(/\s+/).map(Number);
  const W = head[0];
  const H = head[1];
  const clue = (s: string | undefined): number[] => {
    const out: number[] = [];
    if (s === undefined) return out;
    for (const t of s.trim().split(/\s+/)) {
      if (t.length === 0) continue;
      const v = Number(t);
      if (v > 0) out.push(v);
    }
    return out;
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let i = 0; i < H; i++) rows.push(clue(lines[1 + i]));
  for (let i = 0; i < W; i++) cols.push(clue(lines[1 + H + i]));
  return { W, H, rows, cols };
}

class Solver {
  W: number;
  H: number;
  N: number;
  L: number;
  lineLen: Int32Array;
  lineStart: Int32Array;
  lineStride: Int32Array;
  clueOff: Int32Array;
  clueLen: Int32Array;
  clues: Int32Array;
  lc: Int8Array;
  E: Int32Array;
  A: Uint8Array;
  B: Uint8Array;
  D: Int32Array;
  queue: Int32Array;
  inQ: Uint8Array;
  qh: number;
  qn: number;
  work: number;
  limit: number;
  changed: Int32Array;
  nChanged: number;
  track: boolean;

  constructor(p: Puzzle) {
    const W = p.W;
    const H = p.H;
    this.W = W;
    this.H = H;
    this.N = W * H;
    const L = W + H;
    this.L = L;
    this.lineLen = new Int32Array(L);
    this.lineStart = new Int32Array(L);
    this.lineStride = new Int32Array(L);
    this.clueOff = new Int32Array(L);
    this.clueLen = new Int32Array(L);
    const all: number[] = [];
    let maxK = 0;
    for (let l = 0; l < L; l++) {
      const c = l < H ? p.rows[l] : p.cols[l - H];
      this.clueOff[l] = all.length;
      this.clueLen[l] = c.length;
      if (c.length > maxK) maxK = c.length;
      for (const v of c) all.push(v);
      if (l < H) {
        this.lineLen[l] = W;
        this.lineStart[l] = l * W;
        this.lineStride[l] = 1;
      } else {
        this.lineLen[l] = H;
        this.lineStart[l] = l - H;
        this.lineStride[l] = W;
      }
    }
    this.clues = Int32Array.from(all);
    const n = Math.max(W, H);
    this.lc = new Int8Array(n + 1);
    this.E = new Int32Array(n + 2);
    this.A = new Uint8Array((maxK + 2) * (n + 2));
    this.B = new Uint8Array((maxK + 2) * (n + 2));
    this.D = new Int32Array(n + 2);
    this.queue = new Int32Array(L);
    this.inQ = new Uint8Array(L);
    this.qh = 0;
    this.qn = 0;
    this.work = 0;
    this.limit = Infinity;
    this.changed = new Int32Array(this.N);
    this.nChanged = 0;
    this.track = false;
  }

  push(l: number): void {
    if (this.inQ[l]) return;
    this.inQ[l] = 1;
    let t = this.qh + this.qn;
    if (t >= this.L) t -= this.L;
    this.queue[t] = l;
    this.qn++;
  }

  clearQueue(): void {
    while (this.qn > 0) {
      this.inQ[this.queue[this.qh]] = 0;
      this.qh++;
      if (this.qh >= this.L) this.qh = 0;
      this.qn--;
    }
    this.qh = 0;
  }

  pushCell(p: number): void {
    const y = (p / this.W) | 0;
    const x = p - y * this.W;
    this.push(y);
    this.push(this.H + x);
  }

  // Solves line l of grid g against its clue: sets every cell forced by all consistent placements and queues the
  // crossing lines of the cells it sets. Returns false when no placement is consistent.
  solveLine(g: Int8Array, l: number): boolean {
    this.work++;
    const n = this.lineLen[l];
    const st = this.lineStart[l];
    const sd = this.lineStride[l];
    const k = this.clueLen[l];
    const co = this.clueOff[l];
    const cl = this.clues;
    const lc = this.lc;
    const E = this.E;
    const A = this.A;
    const B = this.B;
    const D = this.D;
    const n1 = n + 1;
    E[0] = 0;
    let unk = 0;
    for (let i = 0, p = st; i < n; i++, p += sd) {
      const v = g[p];
      lc[i] = v;
      E[i + 1] = E[i] + (v === EMP ? 1 : 0);
      if (v === UNK) unk++;
    }
    if (unk === 0) {
      // Fully determined: compare its runs with the clue directly.
      let j = 0;
      let run = 0;
      for (let i = 0; i <= n; i++) {
        if (i < n && lc[i] === FIL) run++;
        else if (run > 0) {
          if (j >= k || cl[co + j] !== run) return false;
          j++;
          run = 0;
        }
      }
      return j === k;
    }
    const sz = (k + 1) * n1;
    // Forward: A[j*n1+i] = cells [0,i) can hold blocks 0..j-1.
    A.fill(0, 0, sz);
    A[0] = 1;
    for (let i = 1; i <= n; i++) {
      const c = lc[i - 1];
      A[i] = c !== FIL && A[i - 1] ? 1 : 0;
      for (let j = 1; j <= k; j++) {
        const row = j * n1;
        let v = 0;
        if (c !== FIL && A[row + i - 1]) v = 1;
        else {
          const s = i - cl[co + j - 1];
          if (s >= 0 && E[i] === E[s]) {
            if (s === 0) {
              if (j === 1) v = 1;
            } else if (lc[s - 1] !== FIL && A[row - n1 + s - 1]) v = 1;
          }
        }
        A[row + i] = v;
      }
    }
    if (!A[k * n1 + n]) return false;
    // Backward: B[j*n1+i] = cells [i,n) can hold blocks j..k-1.
    B.fill(0, 0, sz);
    const kr = k * n1;
    B[kr + n] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const c = lc[i];
      B[kr + i] = c !== FIL && B[kr + i + 1] ? 1 : 0;
      for (let j = k - 1; j >= 0; j--) {
        const row = j * n1;
        let v = 0;
        if (c !== FIL && B[row + i + 1]) v = 1;
        else {
          const e = i + cl[co + j];
          if (e <= n && E[e] === E[i]) {
            if (e === n) {
              if (j === k - 1) v = 1;
            } else if (lc[e] !== FIL && B[row + n1 + e + 1]) v = 1;
          }
        }
        B[row + i] = v;
      }
    }
    // Cells some valid placement of a block covers.
    D.fill(0, 0, n + 1);
    for (let j = 0; j < k; j++) {
      const b = cl[co + j];
      const ar = j * n1;
      const br = (j + 1) * n1;
      for (let s = 0; s + b <= n; s++) {
        const e = s + b;
        if (E[e] !== E[s]) continue;
        if (s === 0) {
          if (j !== 0) continue;
        } else if (lc[s - 1] === FIL || !A[ar + s - 1]) continue;
        if (e === n) {
          if (j !== k - 1) continue;
        } else if (lc[e] === FIL || !B[br + e + 1]) continue;
        D[s]++;
        D[e]--;
      }
    }
    const H = this.H;
    const isRow = l < H;
    let acc = 0;
    for (let i = 0, p = st; i < n; i++, p += sd) {
      acc += D[i];
      if (lc[i] !== UNK) continue;
      const canF = acc > 0;
      let canE = false;
      for (let j = 0; j <= k; j++) {
        if (A[j * n1 + i] && B[j * n1 + i + 1]) {
          canE = true;
          break;
        }
      }
      if (canF && canE) continue;
      if (!canF && !canE) return false;
      g[p] = canF ? FIL : EMP;
      if (this.track) this.changed[this.nChanged++] = p;
      this.push(isRow ? H + i : i);
    }
    return true;
  }

  // Runs queued lines to a fixed point. Returns false on a contradiction (the queue is then cleared).
  propagate(g: Int8Array): boolean {
    while (this.qn > 0) {
      const l = this.queue[this.qh];
      this.qh++;
      if (this.qh >= this.L) this.qh = 0;
      this.qn--;
      this.inQ[l] = 0;
      if (!this.solveLine(g, l)) {
        this.clearQueue();
        return false;
      }
    }
    return true;
  }

  countUnknown(g: Int8Array): number {
    let c = 0;
    for (let i = 0; i < this.N; i++) if (g[i] === UNK) c++;
    return c;
  }
}

interface Result {
  grid: Int8Array;
  solved: boolean;
  work: number;
}

// Probes cell p with value v on a copy of g: returns the number of cells set, or -1 on a contradiction.
function probe(S: Solver, g: Int8Array, tmp: Int8Array, p: number, v: number): number {
  tmp.set(g);
  tmp[p] = v;
  S.pushCell(p);
  S.track = true;
  S.nChanged = 0;
  const ok = S.propagate(tmp);
  S.track = false;
  return ok ? S.nChanged + 1 : -1;
}

function solvePuzzle(pz: Puzzle, budget: number): Result {
  const S = new Solver(pz);
  const r = search(S, budget);
  return { grid: r.grid, solved: r.solved, work: S.work };
}

const PROBE_K = 1 << 30;
const VAL_MODE = 0;

function search(S: Solver, budget: number): { grid: Int8Array; solved: boolean } {
  const N = S.N;
  const W = S.W;
  const H = S.H;
  const L = S.L;
  const root = new Int8Array(N);
  for (let l = 0; l < L; l++) S.push(l);
  if (!S.propagate(root)) return { grid: root, solved: false };
  if (S.countUnknown(root) === 0) return { grid: root, solved: true };
  S.limit = S.work + budget;
  const slack = new Int32Array(L);
  for (let l = 0; l < L; l++) {
    let s = 0;
    const k = S.clueLen[l];
    for (let j = 0; j < k; j++) s += S.clues[S.clueOff[l] + j];
    slack[l] = S.lineLen[l] - (s + Math.max(0, k - 1));
  }
  const known = new Int32Array(L);
  const K = PROBE_K > 0 ? Math.min(PROBE_K, N) : 1;
  const candP = new Int32Array(K);
  const candS = new Int32Array(K);
  const tmpF = new Int8Array(N);
  const tmpE = new Int8Array(N);
  const stackG: Int8Array[] = [];
  const stackP: number[] = [];
  const stackV: number[] = [];
  let best = root;
  let cur: Int8Array | null = root;
  while (true) {
    if (S.work > S.limit) return { grid: best, solved: false };
    if (cur !== null) {
      const g: Int8Array = cur;
      let dead = false;
      let bp = -1;
      let bv = FIL;
      while (true) {
        known.fill(0);
        let unk = 0;
        for (let y = 0, p = 0; y < H; y++) {
          for (let x = 0; x < W; x++, p++) {
            if (g[p] !== UNK) {
              known[y]++;
              known[H + x]++;
            } else unk++;
          }
        }
        if (unk === 0) return { grid: g, solved: true };
        // Top-K unknown cells by (known cells in row and column) minus (slack of row and column).
        let nc = 0;
        for (let y = 0, p = 0; y < H; y++) {
          for (let x = 0; x < W; x++, p++) {
            if (g[p] !== UNK) continue;
            const sc = known[y] + known[H + x] - slack[y] - slack[H + x];
            if (nc === K && sc <= candS[K - 1]) continue;
            let i = nc < K ? nc++ : K - 1;
            while (i > 0 && candS[i - 1] < sc) {
              candS[i] = candS[i - 1];
              candP[i] = candP[i - 1];
              i--;
            }
            candS[i] = sc;
            candP[i] = p;
          }
        }
        if (PROBE_K === 0) {
          bp = candP[0];
          bv = FIL;
          break;
        }
        let forced = false;
        let bestScore = -1;
        bp = -1;
        for (let c = 0; c < nc; c++) {
          if (S.work > S.limit) break;
          const p = candP[c];
          if (g[p] !== UNK) continue;
          const nf = probe(S, g, tmpF, p, FIL);
          const ne = probe(S, g, tmpE, p, EMP);
          if (nf < 0 && ne < 0) {
            dead = true;
            break;
          }
          if (nf < 0 || ne < 0) {
            g.set(nf < 0 ? tmpE : tmpF);
            forced = true;
            continue;
          }
          const mn = nf < ne ? nf : ne;
          const mx = nf < ne ? ne : nf;
          const score = mn * 8192 + mx;
          if (score > bestScore) {
            bestScore = score;
            bp = p;
            if (VAL_MODE === 0) bv = nf >= ne ? FIL : EMP;
            else if (VAL_MODE === 1) bv = nf >= ne ? EMP : FIL;
            else bv = FIL;
          }
        }
        if (dead || S.work > S.limit) break;
        if (!forced) break;
      }
      if (S.work > S.limit) return { grid: best, solved: false };
      if (!dead && bp < 0) continue; // every candidate got fixed: recompute this node
      if (!dead) {
        best = g;
        const child = new Int8Array(N);
        child.set(g);
        child[bp] = bv;
        stackG.push(g);
        stackP.push(bp);
        stackV.push(bv === FIL ? EMP : FIL);
        S.pushCell(bp);
        cur = S.propagate(child) ? child : null;
        continue;
      }
      cur = null;
      continue;
    }
    if (stackG.length === 0) return { grid: best, solved: false };
    const g = stackG.pop() as Int8Array;
    const p = stackP.pop() as number;
    const v = stackV.pop() as number;
    g[p] = v;
    S.pushCell(p);
    cur = S.propagate(g) ? g : null;
  }
}

function gridText(pz: Puzzle, g: Int8Array): string {
  let out = '';
  for (let y = 0; y < pz.H; y++) {
    let line = '';
    for (let x = 0; x < pz.W; x++) line += g[y * pz.W + x] === FIL ? '#' : '.';
    out += line + '\n';
  }
  return out;
}

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(IN).sort();
const puzzles: { id: string; pz: Puzzle | null }[] = [];
for (const id of ids) {
  let pz: Puzzle | null = null;
  try {
    pz = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  } catch {
    pz = null;
  }
  puzzles.push({ id, pz });
}
// Answer every instance trivially first, so a crash later still leaves valid files.
for (const { id, pz } of puzzles) {
  mkdirSync(join(OUT, id), { recursive: true });
  if (pz) writeFileSync(join(OUT, id, 'solution.txt'), gridText(pz, new Int8Array(pz.W * pz.H)));
}
// Smallest first; the unused budget of an instance flows to the ones after it.
const order = puzzles.filter((q) => q.pz !== null).sort((a, b) => {
  const sa = (a.pz as Puzzle).W * (a.pz as Puzzle).H;
  const sb = (b.pz as Puzzle).W * (b.pz as Puzzle).H;
  return sa - sb || (a.id < b.id ? -1 : 1);
});
// Work units are line solves; about 500k of them stay far inside the 60 s wall on the practice set.
const TOTAL_WORK = 500_000;
let remaining = TOTAL_WORK;
const report = false;
for (let i = 0; i < order.length; i++) {
  const { id, pz } = order[i];
  const P = pz as Puzzle;
  const share = Math.floor(remaining / (order.length - i));
  const res = solvePuzzle(P, share);
  remaining -= Math.min(res.work, share);
  if (report) process.stderr.write(`${id} ${P.W}x${P.H} solved=${res.solved} work=${res.work} share=${share}\n`);
  writeFileSync(join(OUT, id, 'solution.txt'), gridText(P, res.grid));
}
