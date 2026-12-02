// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Line solving (exact DP per line) to a fixed point, then depth-first search.
// At each node the solver branches on the line with the fewest consistent
// placements (counted by a capped DP over all lines) and *probes* every
// placement of that line: a placement that contradicts is dropped, and cells
// all surviving trials agree on are set at once. Single-cell branching is
// the fallback when no line has few placements, so the search stays complete.
// All budgets are counted in work units (line solves / placement counts),
// never in wall-clock time, so two executions on one set write the same
// bytes. Node 22, stdlib only, one file.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------- scratch buffers (reused; these routines are never re-entrant) ----------
const MAXL = 128;
const MAXK = 70;
const fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const cnt = new Int32Array((MAXK + 1) * (MAXL + 1));
const eb = new Int32Array(MAXL + 1); // emptyBefore prefix sums
const fb = new Int32Array(MAXL + 1); // filledBefore prefix sums
const canEmpty = new Uint8Array(MAXL);
const fillMark = new Int32Array(MAXL + 1);
const lineBuf = new Int8Array(MAXL);
const lineOut = new Int8Array(MAXL);
const MAXCELLS = 70 * 70;
const trialScratch = [new Uint8Array(MAXCELLS), new Uint8Array(MAXCELLS)];

let work = 0; // global work counter
let opCount = 0; // weighted op counter for the BP-portfolio governor
let workLimit = 0; // set per instance

// ---------- exact line solve ----------
// line: Int8Array of length >= L with 0/1/2 in [0, L). out: Int8Array(L).
// Returns false on contradiction.
function solveLine(line, L, clue, out) {
  const k = clue.length;
  opCount += L * (k + 2) * 3;
  for (let i = 0; i < L; i++) {
    eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
    fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
  }
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = fb[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0; // border cell, never written by the loop below
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = base - W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && eb[i] - eb[s] === 0) {
        if (j === 1) ok = fb[s] === 0;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W1 + i] = fb[L] - fb[i] === 0 ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W1 + L] = 0; // border cell, never written by the loop below
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W1;
    const next = base + W1;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && eb[e] - eb[i] === 0) {
        if (j === k - 1) ok = fb[L] - fb[e] === 0;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) canEmpty[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W1 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W1;
    const next = (j + 1) * W1;
    for (let s = 0; s + len <= L; s++) {
      if (eb[s + len] - eb[s] !== 0) continue;
      const left = j === 0 ? fb[s] === 0 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? fb[L] - fb[e] === 0 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Does a fully-known line satisfy its clue?
function lineFits(line, L, clue) {
  let bi = 0;
  let run = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// ---------- propagation ----------
// Returns 'solved' | 'stuck' | 'contradiction'.
function propagate(p, grid, rowDirty, colDirty) {
  const W = p.width, H = p.height;
  let more = true;
  while (more) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { lineBuf[x] = grid[y * W + x]; if (lineBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) {
        if (!lineFits(lineBuf, W, p.rows[y])) return 'contradiction';
        continue;
      }
      if (++work > workLimit) return 'stuck';
      if (!solveLine(lineBuf, W, p.rows[y], lineOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (lineOut[x] !== lineBuf[x]) { grid[y * W + x] = lineOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { lineBuf[y] = grid[y * W + x]; if (lineBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) {
        if (!lineFits(lineBuf, H, p.cols[x])) return 'contradiction';
        continue;
      }
      if (++work > workLimit) return 'stuck';
      if (!solveLine(lineBuf, H, p.cols[x], lineOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (lineOut[y] !== lineBuf[y]) { grid[y * W + x] = lineOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// ---------- placement counting (capped) ----------
function countPlacements(line, L, clue, cap) {
  work++;
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
    fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
  }
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) cnt[i] = fb[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) cnt[j * W1] = 0; // border cell, never written by the loop below
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = base - W1;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && eb[i] - eb[s] === 0) {
        let add;
        if (j === 1) add = fb[s] === 0 ? 1 : 0;
        else add = s >= 1 && line[s - 1] !== FILLED ? cnt[prev + s - 1] : 0;
        v += add;
        if (v > cap) v = cap + 1;
      }
      cnt[base + i] = v;
    }
  }
  return cnt[k * W1 + L];
}

// ---------- placement enumeration (only for the chosen branch line) ----------
function enumPlacements(line, L, clue, cap) {
  const k = clue.length;
  const out = [];
  const cur = new Uint8Array(L).fill(EMPTY);
  const suf = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suf[j] = suf[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  const rec = (j, start) => {
    if (out.length > cap) return;
    if (j === k) {
      for (let i = start; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    const last = L - suf[j];
    for (let s = start; s <= last; s++) {
      if (s > start && line[s - 1] === FILLED) break;
      let ok = true;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (s + len < L && line[s + len] === FILLED) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      if (out.length > cap) return;
      if (line[s] === FILLED) break;
    }
  };
  rec(0, 0);
  return out;
}

// ---------- probing ----------
// Kit-style single-cell probing: each unknown cell tried both ways; a value
// that contradicts is ruled out, cells both trials agree on are set. Runs
// until a full pass moves nothing or `limit` work is spent. All deductions
// are sound, so stopping early is safe. Mutates grid in place.
// Returns 'solved' | 'stuck' | 'contradiction'.
function probe(p, grid, limit) {
  const W = p.width, H = p.height;
  for (let moved = true; moved;) {
    moved = false;
    const passStartWork = work;
    let passSet = 0;
    for (let cell = 0; cell < grid.length; cell++) {
      if (work > limit) return 'stuck';
      if (grid[cell] !== UNKNOWN) continue;
      if ((cell & 255) === 0 && moved && passSet < 10 && work - passStartWork > 5000) return 'stuck';
      const trials = [];
      for (let vi = 0; vi < 2; vi++) {
        const v = vi === 0 ? FILLED : EMPTY;
        const g = trialScratch[vi];
        g.set(grid);
        g[cell] = v;
        const rd = new Uint8Array(H);
        const cd = new Uint8Array(W);
        rd[(cell / W) | 0] = 1;
        cd[cell % W] = 1;
        const st = propagate(p, g, rd, cd);
        if (st === 'solved') { grid.set(g.subarray(0, W * H)); return 'solved'; }
        if (work > limit) return 'stuck';
        trials.push({ g, st });
      }
      if (trials[0].st === 'contradiction' && trials[1].st === 'contradiction') return 'contradiction';
      if (trials[0].st === 'contradiction') { grid.set(trials[1].g.subarray(0, W * H)); moved = true; passSet++; continue; }
      if (trials[1].st === 'contradiction') { grid.set(trials[0].g.subarray(0, W * H)); moved = true; passSet++; continue; }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && trials[0].g[i] !== UNKNOWN && trials[0].g[i] === trials[1].g[i]) {
          grid[i] = trials[0].g[i];
          changed = true;
          passSet++;
        }
      }
      if (changed) {
        moved = true;
        const st = propagate(p, grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
        if (st !== 'stuck') return st;
      }
    }
    // Abort probing when a pass costs a lot but sets almost nothing: the
    // puzzle is too underconstrained for probing to pay (big random grids).
    if (moved && passSet < 10 && work - passStartWork > 5000) return 'stuck';
  }
  return 'stuck';
}

const NODE_PROBE = 30000;

// ---------- search ----------
function solvePuzzle(p, budget, startGrid, opts) {
  const W = p.width, H = p.height;
  work = 0;
  workLimit = budget;
  const solution = { grid: null };
  let nodes = 0;

  const visit = (grid, rd, cd) => {
    if (work > workLimit) return false;
    let cur = grid;
    let curRd = rd;
    let curCd = cd;
    for (;;) {
      nodes++;
      let status = propagate(p, cur, curRd, curCd);
      if (status === 'contradiction' || work > workLimit) return false;
      if (status === 'solved') { solution.grid = cur; return true; }
      // Full single-cell probing at this node (kit-style): the deduction
      // that collapses medium puzzles. Capped per node; probe() aborts a
      // pass that sets almost nothing, so big underconstrained puzzles
      // stay cheap. Deductions are sound, so stopping early is safe.
      // Skipped outright when the node is very underconstrained (the big
      // puzzles): probing there sets ~nothing.
      let unk = 0;
      for (let i = 0; i < cur.length; i++) if (cur[i] === UNKNOWN) unk++;
      const npCap = opts && opts.nodeProbe !== undefined ? opts.nodeProbe : NODE_PROBE;
      if (unk <= 2500 && npCap > 0) status = probe(p, cur, Math.min(workLimit, work + npCap));
      if (status === 'solved') { solution.grid = cur; return true; }
      if (status === 'contradiction' || work > workLimit) return false;
      // Branch line: among the lines with the fewest unknowns, count
      // placements (capped) for the first few and branch on the line with
      // the fewest; enumerate placements only for that line. Counting every
      // line at every node is too slow on the big puzzles.
      const LINE_CAP = 64;
      let best = null; // {kind, idx, count}
      let bRow = -1, bCol = -1, bUnk = Infinity;
      // collect candidate lines with their unknown counts
      const cands = [];
      for (let y = 0; y < H; y++) {
        let unk = 0;
        for (let x = 0; x < W; x++) if (cur[y * W + x] === UNKNOWN) unk++;
        if (unk === 0) continue;
        if (unk < bUnk) { bUnk = unk; bRow = y; bCol = -1; }
        cands.push([unk, 0, y]);
      }
      for (let x = 0; x < W; x++) {
        let unk = 0;
        for (let y = 0; y < H; y++) if (cur[y * W + x] === UNKNOWN) unk++;
        if (unk === 0) continue;
        if (unk < bUnk) { bUnk = unk; bCol = x; bRow = -1; }
        cands.push([unk, 1, x]);
      }
      cands.sort((a, b) => a[0] - b[0]);
      for (let ci = 0; ci < cands.length && ci < 4; ci++) {
        const [, kind, idx] = cands[ci];
        let n;
        if (kind === 0) {
          for (let x = 0; x < W; x++) lineBuf[x] = cur[idx * W + x];
          n = countPlacements(lineBuf, W, p.rows[idx], LINE_CAP);
        } else {
          for (let y = 0; y < H; y++) lineBuf[y] = cur[y * W + idx];
          n = countPlacements(lineBuf, H, p.cols[idx], LINE_CAP);
        }
        if (n <= LINE_CAP && (!best || n < best.count)) { best = { kind, idx, count: n }; if (n <= 2) break; }
        if (work > workLimit) return false;
      }
      if (best !== null) {
        const kind = best.kind, idx = best.idx;
        let placements;
        if (kind === 0) {
          for (let x = 0; x < W; x++) lineBuf[x] = cur[idx * W + x];
          placements = enumPlacements(lineBuf, W, p.rows[idx], LINE_CAP);
        } else {
          for (let y = 0; y < H; y++) lineBuf[y] = cur[y * W + idx];
          placements = enumPlacements(lineBuf, H, p.cols[idx], LINE_CAP);
        }
        // Probe every placement of the branch line.
        const survivors = [];
        for (const pl of placements) {
          const g = trialScratch[0];
          g.set(cur);
          const rd2 = new Uint8Array(H);
          const cd2 = new Uint8Array(W);
          if (kind === 0) {
            for (let x = 0; x < W; x++) { g[idx * W + x] = pl[x]; cd2[x] = 1; }
          } else {
            for (let y = 0; y < H; y++) { g[y * W + idx] = pl[y]; rd2[y] = 1; }
          }
          const st = propagate(p, g, rd2, cd2);
          if (st === 'solved') { solution.grid = g.slice(0, W * H); return true; }
          if (st === 'contradiction') continue;
          if (work > workLimit) return false;
          survivors.push(g.slice(0, W * H));
        }
        if (survivors.length === 0) return false;
        if (survivors.length === 1) { cur = survivors[0]; curRd = new Uint8Array(H); curCd = new Uint8Array(W); continue; }
        // Cells every survivor agrees on are forced.
        let changed = false;
        const rd3 = new Uint8Array(H);
        const cd3 = new Uint8Array(W);
        for (let i = 0; i < cur.length; i++) {
          if (cur[i] !== UNKNOWN) continue;
          const v = survivors[0][i];
          if (v === UNKNOWN) continue;
          let agree = true;
          for (let s = 1; s < survivors.length; s++) if (survivors[s][i] !== v) { agree = false; break; }
          if (agree) {
            cur[i] = v;
            rd3[(i / W) | 0] = 1;
            cd3[i % W] = 1;
            changed = true;
          }
        }
        if (changed) { curRd = rd3; curCd = cd3; continue; }
        // No progress from probing: branch on the surviving placements.
        for (const g of survivors) {
          if (visit(g, new Uint8Array(H), new Uint8Array(W))) return true;
          if (work > workLimit) return false;
        }
        return false;
      }
      // Fallback: single-cell branch on the first unknown cell of the
      // line with the fewest unknowns.
      let cell = -1;
      if (bRow >= 0) {
        for (let x = 0; x < W; x++) if (cur[bRow * W + x] === UNKNOWN) { cell = bRow * W + x; break; }
      } else {
        for (let y = 0; y < H; y++) if (cur[y * W + bCol] === UNKNOWN) { cell = y * W + bCol; break; }
      }
      for (const v of [FILLED, EMPTY]) {
        const g = cur.slice();
        g[cell] = v;
        const rd2 = new Uint8Array(H);
        const cd2 = new Uint8Array(W);
        rd2[(cell / W) | 0] = 1;
        cd2[cell % W] = 1;
        if (visit(g, rd2, cd2)) return true;
        if (work > workLimit) return false;
      }
      return false;
    }
  };

  const rd = new Uint8Array(H).fill(1);
  const cd = new Uint8Array(W).fill(1);
  // Root probing first: it collapses the medium puzzles almost completely.
  // Capped so the big underconstrained puzzles do not burn the budget.
  const grid0 = startGrid ? Uint8Array.from(startGrid) : new Uint8Array(W * H);
  const r0 = propagate(p, grid0, rd, cd);
  if (r0 === 'solved') return { grid: grid0, work, nodes };
  if (r0 === 'contradiction') return { grid: null, work, nodes };
  if (!opts || opts.rootProbe !== false) {
    const probeLimit = Math.min(workLimit, work + Math.floor(budget * 0.8));
    const rp = probe(p, grid0, probeLimit);
    if (rp === 'solved') return { grid: grid0, work, nodes };
    if (rp === 'contradiction') return { grid: null, work, nodes };
  }
  visit(grid0, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
  return { grid: solution.grid, work, nodes };
}



// ---------- seeded exact search (kit-style: full probing at every node) ----------
// Full single-cell probing with no early abort is the deduction engine that
// cracks heavily-seeded instances: at the root of a good seed it determines
// nearly every free cell. Uses the shared work counter; workLimit is the cap.
function probeFull(p, grid) {
  const W = p.width, H = p.height;
  let st = propagate(p, grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
  if (st !== 'stuck' || work > workLimit) return st;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const trials = [];
      for (let vi = 0; vi < 2; vi++) {
        const g = new Uint8Array(grid);
        g[cell] = vi === 0 ? FILLED : EMPTY;
        const rd = new Uint8Array(H);
        const cd = new Uint8Array(W);
        rd[(cell / W) | 0] = 1;
        cd[cell % W] = 1;
        const tst = propagate(p, g, rd, cd);
        trials.push({ g, st: tst });
        if (tst === 'solved') { grid.set(g); return 'solved'; }
        if (work > workLimit) return 'stuck';
      }
      const [a, b] = trials;
      if (a.st === 'contradiction' && b.st === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.st === 'contradiction') { grid.set(b.g); changed = true; }
      else if (b.st === 'contradiction') { grid.set(a.g); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.g[i] !== UNKNOWN && a.g[i] === b.g[i]) { grid[i] = a.g[i]; changed = true; }
        }
        if (changed) {
          st = propagate(p, grid, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
          if (st !== 'stuck') return st;
        }
      }
      if (changed) moved = true;
      if (work > workLimit) return 'stuck';
    }
  }
  return 'stuck';
}

function branchCellK(p, grid) {
  const W = p.width, H = p.height;
  let best = -1, bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// Returns a solved FILLED/EMPTY grid or null. Budget in line-solve work.
function seededSearch(p, start, budget) {
  work = 0;
  workLimit = budget;
  let solution = null;
  let out = false;
  const visit = (grid) => {
    if (out || solution) return;
    const status = probeFull(p, grid);
    if (work > workLimit) { out = true; return; }
    if (status === 'contradiction') return;
    if (status === 'solved') { solution = grid; return; }
    const cell = branchCellK(p, grid);
    if (cell < 0) return;
    for (const v of [FILLED, EMPTY]) {
      const g = Uint8Array.from(grid);
      g[cell] = v;
      visit(g);
      if (out || solution) return;
    }
  };
  visit(Uint8Array.from(start));
  return solution;
}

// ---------- big instances: belief propagation + repair portfolio ----------
// Loopy BP over the row/column clue-automaton factor graph lands within a
// few flips of a solution on the loose 60-70 puzzles where exact search
// thrashes; exact-distance descent, exhaustive polish, a seeded exact
// search (fixed cells outside a widening window around the bad lines) and
// a min-conflicts finisher then close it. All steps are deterministic:
// fixed iteration counts, op budgets, and a PRNG seeded from the clues.
function buildDFA(clue) {
  const K = clue.length;
  const out0 = [], out1 = [], accept = [];
  const newState = () => { out0.push(-1); out1.push(-1); accept.push(0); return out0.length - 1; };
  const lead = newState();
  if (K === 0) { out0[lead] = lead; accept[lead] = 1; return { out0: Int32Array.from(out0), out1: Int32Array.from(out1), accept: Uint8Array.from(accept), S: 1, start: lead }; }
  const blockState = [];
  for (let j = 0; j < K; j++) { const arr = [null]; for (let t = 1; t <= clue[j]; t++) arr.push(newState()); blockState.push(arr); }
  const gapAfter = [];
  for (let j = 0; j < K - 1; j++) gapAfter.push(newState());
  const fin = newState();
  out0[lead] = lead; out1[lead] = blockState[0][1];
  for (let j = 0; j < K; j++) {
    const len = clue[j];
    for (let t = 1; t < len; t++) out1[blockState[j][t]] = blockState[j][t + 1];
    const last = blockState[j][len];
    if (j === K - 1) accept[last] = 1; // only the FINAL block's end may end a line
    if (j < K - 1) { out0[last] = gapAfter[j]; out0[gapAfter[j]] = gapAfter[j]; out1[gapAfter[j]] = blockState[j + 1][1]; }
    else out0[last] = fin;
  }
  out0[fin] = fin; accept[fin] = 1;
  return { out0: Int32Array.from(out0), out1: Int32Array.from(out1), accept: Uint8Array.from(accept), S: out0.length, start: lead };
}

const DINF = 1e9;
class LineTab {
  constructor(dfa, L) { this.dfa = dfa; this.L = L; this.F = new Int32Array((L + 1) * dfa.S); this.B = new Int32Array((L + 1) * dfa.S); this.dist = 0; }
  compute(bits) {
    opCount += this.L * this.dfa.S * 2;
    const { out0, out1, accept, S, start } = this.dfa;
    const L = this.L, F = this.F, B = this.B;
    F.fill(DINF, 0, S); F[start] = 0;
    for (let i = 0; i < L; i++) {
      const b = bits[i], base = i * S, nb = (i + 1) * S;
      F.fill(DINF, nb, nb + S);
      for (let s = 0; s < S; s++) {
        const f = F[base + s];
        if (f >= DINF) continue;
        const s0 = out0[s]; if (s0 >= 0) { const v = f + (b === 0 ? 0 : 1); if (v < F[nb + s0]) F[nb + s0] = v; }
        const s1 = out1[s]; if (s1 >= 0) { const v = f + (b === 1 ? 0 : 1); if (v < F[nb + s1]) F[nb + s1] = v; }
      }
    }
    let d = DINF;
    for (let s = 0; s < S; s++) if (accept[s] && F[L * S + s] < d) d = F[L * S + s];
    this.dist = d;
    B.fill(DINF, L * S, L * S + S);
    for (let s = 0; s < S; s++) if (accept[s]) B[L * S + s] = 0;
    for (let i = L - 1; i >= 0; i--) {
      const b = bits[i], base = i * S, nb = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        let best = DINF;
        const s0 = out0[s]; if (s0 >= 0) { const v = (b === 0 ? 0 : 1) + B[nb + s0]; if (v < best) best = v; }
        const s1 = out1[s]; if (s1 >= 0) { const v = (b === 1 ? 0 : 1) + B[nb + s1]; if (v < best) best = v; }
        B[base + s] = best;
      }
    }
    return d;
  }
  distWith(bits, i, v) {
    opCount += this.dfa.S;
    if (bits[i] === v) return this.dist;
    const { out0, out1, S } = this.dfa;
    const F = this.F, B = this.B, cur = bits[i];
    const base = i * S, nb = (i + 1) * S;
    let best = DINF;
    for (let s = 0; s < S; s++) {
      const f = F[base + s];
      if (f >= DINF) continue;
      const s0 = out0[s];
      if (s0 >= 0) { const val = f + (0 === cur ? 1 : 0) + B[nb + s0]; if (val < best) best = val; }
      const s1 = out1[s];
      if (s1 >= 0) { const val = f + (1 === cur ? 1 : 0) + B[nb + s1]; if (val < best) best = val; }
    }
    return best;
  }
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function puzzleSeed(p) {
  let seed = 2166136261 >>> 0;
  const mix = (n) => { seed ^= (n + 1) >>> 0; seed = Math.imul(seed, 16777619) >>> 0; };
  mix(p.width); mix(p.height);
  for (const c of p.rows) { mix(c.length); for (const v of c) mix(v); }
  for (const c of p.cols) { mix(c.length); for (const v of c) mix(v); }
  return seed >>> 0;
}

// Weighted F/B for one line under BP: w[i] = P(cell i = 1) from the other
// direction; marg[i] = this factor's P(cell i = 1), cavity-correct.
function lineMarginalsBP(dfa, L, w, F, B, marg) {
  opCount += L * dfa.S * 2;
  const { out0, out1, accept, S, start } = dfa;
  F.fill(0, 0, S); F[start] = 1;
  for (let i = 0; i < L; i++) {
    const base = i * S, nb = (i + 1) * S;
    F.fill(0, nb, nb + S);
    const w1 = w[i], w0 = 1 - w1;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const f = F[base + s];
      if (f === 0) continue;
      const s0 = out0[s]; if (s0 >= 0) F[nb + s0] += f * w0;
      const s1 = out1[s]; if (s1 >= 0) F[nb + s1] += f * w1;
    }
    for (let s = 0; s < S; s++) sum += F[nb + s];
    if (sum === 0) return false;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) F[nb + s] *= inv;
  }
  B.fill(0, L * S, L * S + S);
  for (let s = 0; s < S; s++) if (accept[s]) B[L * S + s] = 1;
  for (let i = L - 1; i >= 0; i--) {
    const base = i * S, nb = (i + 1) * S;
    const w1 = w[i], w0 = 1 - w1;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      const s0 = out0[s]; if (s0 >= 0) v += w0 * B[nb + s0];
      const s1 = out1[s]; if (s1 >= 0) v += w1 * B[nb + s1];
      B[base + s] = v;
      sum += v;
    }
    if (sum > 0) { const inv = 1 / sum; for (let s = 0; s < S; s++) B[base + s] *= inv; }
  }
  for (let i = 0; i < L; i++) {
    const base = i * S, nb = (i + 1) * S;
    let m0 = 0, m1 = 0;
    for (let s = 0; s < S; s++) {
      const f = F[base + s];
      if (f === 0) continue;
      const s0 = out0[s]; if (s0 >= 0) m0 += f * B[nb + s0];
      const s1 = out1[s]; if (s1 >= 0) m1 += f * B[nb + s1];
    }
    const tot = m0 + m1;
    marg[i] = tot > 0 ? m1 / tot : w[i];
  }
  return true;
}

function solveBP(p, rowDFA, colDFA, iters, dampIn, fixed, initNoise) {
  const W = p.width, H = p.height, N = W * H;
  const mR = new Float64Array(N).fill(0.5);
  const mC = new Float64Array(N).fill(0.5);
  if (initNoise) {
    const rnd = mulberry32((puzzleSeed(p) ^ 0x5eed) >>> 0);
    for (let i = 0; i < N; i++) {
      mR[i] = Math.min(0.95, Math.max(0.05, 0.5 + initNoise * (rnd() - 0.5)));
      mC[i] = Math.min(0.95, Math.max(0.05, 0.5 + initNoise * (rnd() - 0.5)));
    }
  }
  const maxS = Math.max(...rowDFA.map((d) => d.S), ...colDFA.map((d) => d.S));
  const maxL = Math.max(W, H);
  const F = new Float64Array((maxL + 1) * maxS);
  const B = new Float64Array((maxL + 1) * maxS);
  const w = new Float64Array(maxL);
  const marg = new Float64Array(maxL);
  const damp = dampIn ?? 0.5;
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { const c = y * W + x; w[x] = fixed && fixed[c] >= 0 ? (fixed[c] === 1 ? 0.999999 : 0.000001) : mC[c]; }
      if (!lineMarginalsBP(rowDFA[y], W, w, F, B, marg)) continue;
      for (let x = 0; x < W; x++) {
        const c = y * W + x;
        const nv = Math.min(0.999999, Math.max(0.000001, marg[x]));
        mR[c] = Math.exp(damp * Math.log(mR[c]) + (1 - damp) * Math.log(nv));
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { const c = y * W + x; w[y] = fixed && fixed[c] >= 0 ? (fixed[c] === 1 ? 0.999999 : 0.000001) : mR[c]; }
      if (!lineMarginalsBP(colDFA[x], H, w, F, B, marg)) continue;
      for (let y = 0; y < H; y++) {
        const c = y * W + x;
        const nv = Math.min(0.999999, Math.max(0.000001, marg[y]));
        mC[c] = Math.exp(damp * Math.log(mC[c]) + (1 - damp) * Math.log(nv));
      }
    }
  }
  const grid = new Uint8Array(N);
  const belief = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    if (fixed && fixed[i] >= 0) { grid[i] = fixed[i]; belief[i] = fixed[i]; continue; }
    const a = mR[i], b = mC[i];
    const p1 = a * b, p0 = (1 - a) * (1 - b);
    belief[i] = p1 + p0 > 0 ? p1 / (p1 + p0) : 0.5;
    grid[i] = p1 >= p0 ? 1 : 0;
  }
  return { grid, belief };
}

// Shared tab state for the repair phases of one instance.
function makeRepair(p, grid0) {
  const W = p.width, H = p.height, N = W * H;
  const grid = Uint8Array.from(grid0);
  const gridT = new Uint8Array(N);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) gridT[x * H + y] = grid[y * W + x];
  const rowDFA = p.rows.map(buildDFA);
  const colDFA = p.cols.map(buildDFA);
  const rowTabs = rowDFA.map((d) => new LineTab(d, W));
  const colTabs = colDFA.map((d) => new LineTab(d, H));
  const rowDist = new Int32Array(H), colDist = new Int32Array(W);
  function refreshRows() { let t = 0; for (let y = 0; y < H; y++) { rowDist[y] = rowTabs[y].compute(grid.subarray(y * W, y * W + W)); t += rowDist[y]; } return t; }
  function refreshCols() { let t = 0; for (let x = 0; x < W; x++) { colDist[x] = colTabs[x].compute(gridT.subarray(x * H, x * H + H)); t += colDist[x]; } return t; }
  let total = refreshRows() + refreshCols();
  return {
    p, W, H, N, grid, gridT, rowDFA, colDFA, rowTabs, colTabs, rowDist, colDist,
    refreshRows, refreshCols,
    get total() { return total; },
    set total(v) { total = v; },
    syncTotal() { total = 0; for (let y = 0; y < H; y++) total += rowDist[y]; for (let x = 0; x < W; x++) total += colDist[x]; return total; },
  };
}

const dpA2 = new Float64Array(96 * 96);
const placeBuf2 = new Uint8Array(96);
function bestPlacement2(clue, L, cc0, cc1) {
  const K = clue.length, S = L + 1;
  let acc = 0;
  for (let i = L; i >= 0; i--) { dpA2[K * S + i] = acc; if (i > 0) acc += cc0[i - 1]; }
  for (let j = K - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L; i >= 0; i--) {
      let best = Infinity;
      if (i < L) best = cc0[i] + dpA2[j * S + i + 1];
      if (i + len <= L) {
        let bc = 0;
        for (let t = 0; t < len; t++) bc += cc1[i + t];
        const after = i + len;
        let rest;
        if (j === K - 1) rest = dpA2[(j + 1) * S + after];
        else if (after < L) rest = cc0[after] + dpA2[(j + 1) * S + after + 1];
        else rest = Infinity;
        if (bc + rest < best) best = bc + rest;
      }
      dpA2[j * S + i] = best;
    }
  }
  placeBuf2.fill(0, 0, L);
  let j = 0, i = 0;
  while (j < K && i < L) {
    const len = clue[j], cur = dpA2[j * S + i];
    if (i < L && cc0[i] + dpA2[j * S + i + 1] === cur) { i++; continue; }
    for (let t = 0; t < len; t++) placeBuf2[i + t] = 1;
    i += len; j++;
    if (j < K) i++;
  }
  return dpA2[0];
}

function descent(R) {
  const { p, W, H, grid, gridT, rowTabs, colTabs, rowDist, colDist } = R;
  const c0 = new Float64Array(96), c1 = new Float64Array(96);
  let sweeps = 0;
  while (R.total > 0 && sweeps < 20) {
    sweeps++;
    let improved = false;
    for (let y = 0; y < H && R.total > 0; y++) {
      let curSum = 0;
      for (let x = 0; x < W; x++) {
        const bits = gridT.subarray(x * H, x * H + H);
        c1[x] = colTabs[x].distWith(bits, y, 1);
        c0[x] = colTabs[x].distWith(bits, y, 0);
        curSum += colDist[x];
      }
      const cost = bestPlacement2(p.rows[y], W, c0, c1);
      if (cost < curSum) {
        for (let x = 0; x < W; x++) { grid[y * W + x] = placeBuf2[x]; gridT[x * H + y] = placeBuf2[x]; }
        rowDist[y] = 0;
        R.total = R.refreshCols() + rowDist.reduce((a, b) => a + b, 0);
        improved = true;
      }
    }
    for (let x = 0; x < W && R.total > 0; x++) {
      let curSum = 0;
      for (let y = 0; y < H; y++) {
        const bits = grid.subarray(y * W, y * W + W);
        c1[y] = rowTabs[y].distWith(bits, x, 1);
        c0[y] = rowTabs[y].distWith(bits, x, 0);
        curSum += rowDist[y];
      }
      const cost = bestPlacement2(p.cols[x], H, c0, c1);
      if (cost < curSum) {
        for (let y = 0; y < H; y++) { grid[y * W + x] = placeBuf2[y]; gridT[x * H + y] = placeBuf2[y]; }
        colDist[x] = 0;
        R.total = R.refreshRows() + colDist.reduce((a, b) => a + b, 0);
        improved = true;
      }
    }
    if (!improved) break;
  }
}

function polish(R, maxRounds) {
  const { W, H, N, grid, gridT, rowTabs, colTabs } = R;
  let rounds = 0;
  while (R.total > 0 && rounds < maxRounds) {
    rounds++;
    const rd = R.rowDist, cd = R.colDist;
    // steepest single flip over all cells
    let bestGain = 0, bestCellP = -1;
    for (let cell = 0; cell < N; cell++) {
      const cx = cell % W, cy = (cell / W) | 0, nv = grid[cell] ^ 1;
      const nr = rowTabs[cy].distWith(grid.subarray(cy * W, cy * W + W), cx, nv);
      const nc = colTabs[cx].distWith(gridT.subarray(cx * H, cx * H + H), cy, nv);
      const gain = (rd[cy] - nr) + (cd[cx] - nc);
      if (gain > bestGain) { bestGain = gain; bestCellP = cell; }
    }
    if (bestCellP >= 0) {
      const cx = bestCellP % W, cy = (bestCellP / W) | 0;
      grid[bestCellP] ^= 1;
      gridT[cx * H + cy] = grid[bestCellP];
      R.refreshRows(); R.refreshCols(); R.syncTotal();
      continue;
    }
    // 2-flip search over cells in bad lines (skipped when the pool is huge:
    // at high distance it costs seconds and almost never finds a pair)
    if (R.total > 10) break;
    const pool = [];
    const inPool = new Uint8Array(N);
    for (let y = 0; y < H; y++) if (rd[y] > 0) for (let x = 0; x < W; x++) { const c = y * W + x; if (!inPool[c]) { inPool[c] = 1; pool.push(c); } }
    for (let x = 0; x < W; x++) if (cd[x] > 0) for (let y = 0; y < H; y++) { const c = y * W + x; if (!inPool[c]) { inPool[c] = 1; pool.push(c); } }
    let applied = false;
    outer: for (let ii = 0; ii < pool.length; ii++) {
      const c1 = pool[ii], x1 = c1 % W, y1 = (c1 / W) | 0;
      grid[c1] ^= 1; gridT[x1 * H + y1] = grid[c1];
      const r1 = rowTabs[y1].compute(grid.subarray(y1 * W, y1 * W + W));
      const cc1 = colTabs[x1].compute(gridT.subarray(x1 * H, x1 * H + H));
      const dAfter1 = R.total - rd[y1] - cd[x1] + r1 + cc1;
      if (dAfter1 <= R.total) {
        const rd1 = new Int32Array(H), cd1 = new Int32Array(W);
        for (let y = 0; y < H; y++) rd1[y] = rowTabs[y].compute(grid.subarray(y * W, y * W + W));
        for (let x = 0; x < W; x++) cd1[x] = colTabs[x].compute(gridT.subarray(x * H, x * H + H));
        const pool2 = [];
        const inP2 = new Uint8Array(N);
        for (let y = 0; y < H; y++) if (rd1[y] > 0) for (let x = 0; x < W; x++) { const c = y * W + x; if (!inP2[c]) { inP2[c] = 1; pool2.push(c); } }
        for (let x = 0; x < W; x++) if (cd1[x] > 0) for (let y = 0; y < H; y++) { const c = y * W + x; if (!inP2[c]) { inP2[c] = 1; pool2.push(c); } }
        for (const c2 of pool2) {
          if (c2 === c1) continue;
          const x2 = c2 % W, y2 = (c2 / W) | 0;
          grid[c2] ^= 1; gridT[x2 * H + y2] = grid[c2];
          const r2 = rowTabs[y2].compute(grid.subarray(y2 * W, y2 * W + W));
          const cc2 = colTabs[x2].compute(gridT.subarray(x2 * H, x2 * H + H));
          const d2 = dAfter1 - rd1[y2] - cd1[x2] + r2 + cc2;
          if (d2 < R.total) { applied = true; break outer; }
          grid[c2] ^= 1; gridT[x2 * H + y2] = grid[c2];
          rowTabs[y2].compute(grid.subarray(y2 * W, y2 * W + W));
          colTabs[x2].compute(gridT.subarray(x2 * H, x2 * H + H));
        }
      }
      grid[c1] ^= 1; gridT[x1 * H + y1] = grid[c1];
      rowTabs[y1].compute(grid.subarray(y1 * W, y1 * W + W));
      colTabs[x1].compute(gridT.subarray(x1 * H, x1 * H + H));
    }
    if (applied) { R.refreshRows(); R.refreshCols(); R.syncTotal(); continue; }
    break;
  }
}

function mcFinish(R, maxSteps) {
  const { W, H, N, grid, gridT, rowTabs, colTabs, rowDist, colDist } = R;
  const rowBits = [], colBits = [];
  for (let y = 0; y < H; y++) rowBits.push(grid.slice(y * W, y * W + W));
  for (let x = 0; x < W; x++) colBits.push(gridT.slice(x * H, x * H + H));
  const syncBits = () => {
    for (let y = 0; y < H; y++) rowBits[y].set(grid.subarray(y * W, y * W + W));
    for (let x = 0; x < W; x++) colBits[x].set(gridT.subarray(x * H, x * H + H));
  };
  const rnd = mulberry32((puzzleSeed(R.p) ^ 0xf17) >>> 0);
  const tabu = new Int32Array(N);
  let best = grid.slice(), bestTotal = R.total;
  let steps = 0, sinceImprove = 0;
  while (R.total > 0 && steps < maxSteps) {
    steps++;
    let isRow = true, idx = -1, worst = 0;
    for (let t = 0; t < 6; t++) {
      if (rnd() < 0.5) { const y = (rnd() * H) | 0; if (rowDist[y] > worst) { worst = rowDist[y]; isRow = true; idx = y; } }
      else { const x = (rnd() * W) | 0; if (colDist[x] > worst) { worst = colDist[x]; isRow = false; idx = x; } }
    }
    if (idx < 0) {
      for (let y = 0; y < H && idx < 0; y++) if (rowDist[y] > 0) { isRow = true; idx = y; }
      for (let x = 0; x < W && idx < 0; x++) if (colDist[x] > 0) { isRow = false; idx = x; }
      if (idx < 0) break;
    }
    let bestCell = -1, bestDelta = Infinity, bestNewR = 0, bestNewC = 0;
    const L = isRow ? W : H;
    for (let i = 0; i < L; i++) {
      const cx = isRow ? i : idx, cy = isRow ? idx : i;
      const cell = cy * W + cx;
      const nv = grid[cell] ^ 1;
      const nr = rowTabs[cy].distWith(rowBits[cy], cx, nv);
      const nc = colTabs[cx].distWith(colBits[cx], cy, nv);
      const delta = (nr - rowDist[cy]) + (nc - colDist[cx]);
      const isTabu = tabu[cell] > steps - 12;
      if (isTabu && R.total + delta >= bestTotal) continue;
      if (delta < bestDelta || (delta === bestDelta && rnd() < 0.25)) { bestDelta = delta; bestCell = cell; bestNewR = nr; bestNewC = nc; }
    }
    if (bestCell < 0 || rnd() < 0.03) {
      const i = (rnd() * L) | 0;
      bestCell = isRow ? idx * W + i : i * W + idx;
      const cx = bestCell % W, cy = (bestCell / W) | 0, nv = grid[bestCell] ^ 1;
      bestNewR = rowTabs[cy].distWith(rowBits[cy], cx, nv);
      bestNewC = colTabs[cx].distWith(colBits[cx], cy, nv);
      bestDelta = (bestNewR - rowDist[cy]) + (bestNewC - colDist[cx]);
    }
    const bx = bestCell % W, by = (bestCell / W) | 0;
    grid[bestCell] ^= 1;
    gridT[bx * H + by] = grid[bestCell];
    rowBits[by][bx] = grid[bestCell];
    colBits[bx][by] = grid[bestCell];
    tabu[bestCell] = steps;
    rowDist[by] = bestNewR; colDist[bx] = bestNewC;
    rowTabs[by].compute(rowBits[by]);
    colTabs[bx].compute(colBits[bx]);
    R.total += bestDelta;
    if (R.total < bestTotal) { bestTotal = R.total; best = grid.slice(); sinceImprove = 0; if (R.total === 0) break; }
    else sinceImprove++;
    if (sinceImprove > 3000) {
      grid.set(best);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) gridT[x * H + y] = grid[y * W + x];
      syncBits();
      R.refreshRows(); R.refreshCols(); R.syncTotal();
      const badCells = [];
      for (let y = 0; y < H; y++) if (rowDist[y] > 0) for (let x = 0; x < W; x++) badCells.push(y * W + x);
      for (let x = 0; x < W; x++) if (colDist[x] > 0) for (let y = 0; y < H; y++) badCells.push(y * W + x);
      const kn = Math.min(badCells.length, 6 + ((rnd() * 16) | 0));
      for (let k = 0; k < kn; k++) {
        const cell = badCells[(rnd() * badCells.length) | 0];
        grid[cell] ^= 1;
        gridT[(cell % W) * H + ((cell / W) | 0)] = grid[cell];
      }
      syncBits();
      R.refreshRows(); R.refreshCols(); R.syncTotal();
      if (R.total < bestTotal) { bestTotal = R.total; best = grid.slice(); }
      sinceImprove = 0;
    }
  }
  if (bestTotal < R.total) { grid.set(best); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) gridT[x * H + y] = grid[y * W + x]; R.refreshRows(); R.refreshCols(); R.syncTotal(); }
  return steps;
}

// Seed grid for the exact search: cells within `win` of a bad line stay
// UNKNOWN; every other cell is fixed at the current grid's value.
function seedGridFor(p, grid01, win) {
  const W = p.width, H = p.height;
  const lb = new Int8Array(Math.max(W, H));
  const badR = [], badC = [];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) lb[x] = grid01[y * W + x] === 1 ? FILLED : EMPTY;
    if (!lineFits(lb, W, p.rows[y])) badR.push(y);
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) lb[y] = grid01[y * W + x] === 1 ? FILLED : EMPTY;
    if (!lineFits(lb, H, p.cols[x])) badC.push(x);
  }
  const freeR = new Uint8Array(H), freeC = new Uint8Array(W);
  for (const r of badR) for (let y = Math.max(0, r - win); y <= Math.min(H - 1, r + win); y++) freeR[y] = 1;
  for (const c of badC) for (let x = Math.max(0, c - win); x <= Math.min(W - 1, c + win); x++) freeC[x] = 1;
  const start = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    start[y * W + x] = (freeR[y] || freeC[x]) ? UNKNOWN : (grid01[y * W + x] === 1 ? FILLED : EMPTY);
  }
  return start;
}

function toFilledGrid(p, grid01) {
  const out = new Uint8Array(p.width * p.height);
  for (let i = 0; i < out.length; i++) out[i] = grid01[i] === 1 ? FILLED : EMPTY;
  return out;
}


// Governor: one deterministic op account for the whole set, charged in
// rough microsecond equivalents calibrated on the build VM. BP-portfolio
// phases charge it; when it runs low, later phases shrink or skip, so the
// set's worst-case wall stays bounded however hard the draw is.
let govLeft = 22000000;

// Reinforced BP: plain loopy BP plus a per-cell prior that is pulled toward
// the current belief after every round (geometric reinforcement, clamped).
// Plain BP stalls unpolarized on the hardest draws (raw distance ~350);
// reinforcement snaps it into a coherent basin (raw ~25-70 on the same
// draws). Best round (by exact distance) wins, so it never does worse than
// its own trajectory. Deterministic: fixed rounds, no clock, no PRNG.
function solveRBP(p, rowDFA, colDFA, rounds, itersPer, damp, gamma) {
  const W = p.width, H = p.height, N = W * H;
  const mR = new Float64Array(N).fill(0.5);
  const mC = new Float64Array(N).fill(0.5);
  const prior = new Float64Array(N);
  const maxS = Math.max(...rowDFA.map((d) => d.S), ...colDFA.map((d) => d.S));
  const maxL = Math.max(W, H);
  const F = new Float64Array((maxL + 1) * maxS);
  const B = new Float64Array((maxL + 1) * maxS);
  const w = new Float64Array(maxL);
  const marg = new Float64Array(maxL);
  const clampP = (v) => Math.min(0.999999, Math.max(0.000001, v));
  const sig = (z) => 1 / (1 + Math.exp(-z));
  const logit = (v) => Math.log(v / (1 - v));
  let bestGrid = null, bestRaw = Infinity;
  for (let round = 0; round < rounds; round++) {
    for (let it = 0; it < itersPer; it++) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { const c = y * W + x; w[x] = sig(logit(mC[c]) + prior[c]); }
        if (!lineMarginalsBP(rowDFA[y], W, w, F, B, marg)) continue;
        for (let x = 0; x < W; x++) {
          const c = y * W + x;
          const nv = clampP(marg[x]);
          mR[c] = Math.exp(damp * Math.log(mR[c]) + (1 - damp) * Math.log(nv));
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { const c = y * W + x; w[y] = sig(logit(mR[c]) + prior[c]); }
        if (!lineMarginalsBP(colDFA[x], H, w, F, B, marg)) continue;
        for (let y = 0; y < H; y++) {
          const c = y * W + x;
          const nv = clampP(marg[y]);
          mC[c] = Math.exp(damp * Math.log(mC[c]) + (1 - damp) * Math.log(nv));
        }
      }
    }
    const grid = new Uint8Array(N);
    for (let i = 0; i < N; i++) {
      const a = sig(logit(mR[i]) + prior[i]), b = sig(logit(mC[i]) + prior[i]);
      const p1 = a * b, p0 = (1 - a) * (1 - b);
      const bel = p1 + p0 > 0 ? p1 / (p1 + p0) : 0.5;
      grid[i] = bel >= 0.5 ? 1 : 0;
      prior[i] = Math.max(-6, Math.min(6, prior[i] + gamma * (bel - 0.5) * 2));
    }
    const R = makeRepair(p, grid);
    if (R.total < bestRaw) { bestRaw = R.total; bestGrid = grid.slice(); }
    if (R.total === 0) break;
  }
  return { grid: bestGrid, raw: bestRaw };
}

function badLinesOf(R) {
  const br = [], bc = [];
  for (let y = 0; y < R.H; y++) if (R.rowDist[y] > 0) br.push(y);
  for (let x = 0; x < R.W; x++) if (R.colDist[x] > 0) bc.push(x);
  return { br, bc };
}

// Seed grid that frees a RECTANGLE around the bad-line bounding box (plus
// the bad rows/cols themselves) instead of seedGridFor's full cross. The
// residual error of a near-miss grid is an alternating chain of block
// slides; at low distance the chain is spatially local but leaves the
// cross, which is why cross seeds refute at distance 2 while a rectangle
// seed solves. Only sound as a closer: the returned grid is exact-verified
// by the search itself.
function rectStartFor(R, m) {
  const { W, H } = R;
  const { br, bc } = badLinesOf(R);
  if (!br.length || !bc.length) return null;
  const y0 = Math.max(0, Math.min(...br) - m), y1 = Math.min(H - 1, Math.max(...br) + m);
  const x0 = Math.max(0, Math.min(...bc) - m), x1 = Math.min(W - 1, Math.max(...bc) + m);
  const brS = new Set(br), bcS = new Set(bc);
  const st = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const free = (y >= y0 && y <= y1 && x >= x0 && x <= x1) || brS.has(y) || bcS.has(x);
    st[y * W + x] = free ? UNKNOWN : (R.grid[y * W + x] === 1 ? FILLED : EMPTY);
  }
  return st;
}

// Full BP portfolio for one big instance. Returns a 0/1 grid or null.
function bpPipeline(p) {
  const saved = govLeft;
  const capStart = Math.min(govLeft, 10000000);
  govLeft = capStart;
  const r = bpPipelineInner(p);
  govLeft = Math.max(0, saved - (capStart - govLeft));
  return r;
}

function bpPipelineInner(p) {
  const dbg = process.env.BP_DEBUG ? (m) => console.error('  [bp]', m, 'ms=' + (Date.now() - t0p)) : () => {};
  const t0p = Date.now();
  const rowDFA = p.rows.map(buildDFA);
  const colDFA = p.cols.map(buildDFA);
  const charge = (oc0) => { govLeft -= Math.ceil((opCount - oc0) * 0.008); };

  // Best grid seen anywhere in the portfolio (by exact distance); every
  // late phase works from it, never from a worse basin.
  let bestGrid = null, bestTotal = Infinity;
  const noteGrid = (g01, total) => { if (total < bestTotal) { bestTotal = total; bestGrid = Uint8Array.from(g01); } };
  // Closer-range basins (dist <= 24), best first, deduplicated: Phase D
  // runs the full ladder on each, because different basins seed
  // differently — the variant basin's seeds have closed instances the
  // main basin's could not (set-Q i009, set-S i009).
  const candidates = [];
  const gridHash = (g01) => {
    let h = 0;
    for (let i = 0; i < g01.length; i += 37) h = (h * 31 + g01[i] * (i + 1)) >>> 0;
    return h;
  };
  const noteCandidate = (g01, total) => {
    if (total > 24) return;
    const h = gridHash(g01);
    if (candidates.some((c) => c.h === h)) return;
    candidates.push({ grid: Uint8Array.from(g01), total, h, laddered: false });
    candidates.sort((a, b) => a.total - b.total);
    if (candidates.length > 4) candidates.length = 4;
  };

  // Attempt discipline (mirrors main2's economics, which never starved
  // a set): work budgets are FIXED per attempt type — a div-capped
  // budget strangled two measured wins (rect12 needed 49,701 work;
  // vseed4 needed 100,492) — and the expensive attempt types are
  // COUNTED per instance, with a governor floor under everything.
  const attempts = { seed4: 3, seed10: 1, rect6: 6, rect12: 2, rect20: 2 };
  const trySeed = (start, budget, tag) => {
    if (!start) return null;
    if (tag.startsWith('rect')) {
      let unk = 0;
      for (let i = 0; i < start.length; i++) if (start[i] === UNKNOWN) unk++;
      const lim = tag === 'rect20' ? 0.52 : tag === 'rect12' ? 0.70 : 0.85;
      if (unk > start.length * lim) { dbg(tag + ' skip-size frac=' + (unk / start.length).toFixed(2)); return null; }
    }
    const kind = tag.startsWith('rect') ? tag : tag;
    if (kind in attempts) {
      if (attempts[kind] <= 0) return null;
      attempts[kind]--;
    }
    if (govLeft < 1200000) {
      if (tag !== 'seed0' || govLeft < 300000) return null;
      budget = Math.min(budget, 8000);
    }
    const oc0 = opCount;
    const g = seededSearch(p, start, budget);
    charge(oc0);
    dbg(tag + ' ' + (g ? 'SOLVED' : 'no') + ' work=' + work + ' gov=' + govLeft);
    return g ? to01(p, g) : null;
  };

  // Exact closers from a descended+polished repair state. Per-basin
  // closers are deliberately cheap (seed0 + rect6): an exhausting seed
  // search costs ~50 gov/work, so running the full ladder after every
  // basin would drain the governor before the good basins arrive. The
  // full ladder (rect12/20, seed4/10) runs only from the best grid in
  // the late phases.
  const closersLight = (R) => {
    if (R.total === 0) return R.grid;
    let g = trySeed(seedGridFor(p, R.grid, 0), 15000, 'seed0');
    if (g) return g;
    const { br, bc } = badLinesOf(R);
    if (R.total <= 20 && br.length + bc.length <= 14) {
      g = trySeed(rectStartFor(R, 6), 8000, 'rect6');
      if (g) return g;
    }
    return null;
  };
  const closersMid = (R) => {
    if (R.total === 0) return R.grid;
    let g = closersLight(R);
    if (g) return g;
    const { br, bc } = badLinesOf(R);
    const rects = () => {
      if (R.total > 12 || br.length + bc.length > 14) return null;
      for (const m of [12, 20]) {
        const s = trySeed(rectStartFor(R, m), m === 12 ? 60000 : 45000, 'rect' + m);
        if (s) return s;
      }
      return null;
    };
    // Order by distance: at dist <= 8 the rect ladder holds the proven
    // wins and seed refutations are cheap, so rects go first; at dist
    // 9-20 seed4 is the proven winner (rects mostly exhaust there), so
    // it leads and gets a larger governor slice (div 65) — a 150k-work
    // seed4 win costs ~4.8M gov.
    if (R.total <= 8) {
      g = rects();
      if (g) return g;
      g = trySeed(seedGridFor(p, R.grid, 4), 150000, 'seed4');
      if (g) return g;
    } else {
      g = trySeed(seedGridFor(p, R.grid, 4), 150000, 'seed4');
      if (g) return g;
      g = rects();
      if (g) return g;
    }
    return null;
  };
  // seed10 runs only after every candidate basin has had its seed4:
  // in main2's winning Q-i009 sequence the variant basin's seed4 —
  // not a seed10 from the main basin — was the closer, and a 120k
  // seed10 exhaustion in between would have starved it.
  const seed10FromBest = () => {
    if (!candidates.length || govLeft < 3000000) return null;
    const R = makeRepair(p, candidates[0].grid);
    return trySeed(seedGridFor(p, R.grid, 10), 120000, 'seed10');
  };

  // One basin: repair -> descent -> polish -> note best -> closers. A
  // basin already in close range (dist <= 12) gets the FULL ladder at
  // once, while the governor is still fat; wider basins get the cheap
  // attempts only.
  const runBasin = (grid01, tag) => {
    const oc = opCount;
    const R = makeRepair(p, grid01);
    descent(R);
    if (R.total > 0) polish(R, 10);
    charge(oc);
    noteGrid(R.grid, R.total);
    noteCandidate(R.grid, R.total);
    dbg(tag + ' dist=' + R.total + ' gov=' + govLeft);
    if (R.total === 0) return R.grid;
    if (R.total <= 12) {
      const cand = candidates.find((c) => c.h === gridHash(R.grid));
      if (cand) cand.laddered = true;
      return closersMid(R);
    }
    if (R.total <= 20) return closersLight(R);
    return trySeed(seedGridFor(p, R.grid, 0), 15000, 'seed0');
  };

  // Full closer ladders for every candidate that has not had one yet.
  const phaseD = () => {
    if (!candidates.length || govLeft <= 800000) return null;
    for (const cand of candidates) {
      if (govLeft < 800000) break;
      if (cand.laddered) continue;
      cand.laddered = true;
      const R = makeRepair(p, cand.grid);
      const s = closersMid(R);
      if (s) return s;
    }
    return null;
  };

  // Adaptive min-conflicts: 6k-step bursts (mcFinish restores its own
  // best grid, so bursts compose monotonically). Another burst is
  // bought only when the last one cut the distance by >= 20% or the
  // grid is in endgame range (dist <= 8); the governor reserve stays
  // untouchable outside endgame. At most 8 bursts (48k steps).
  const mcAdaptive = (R, reserve) => {
    let bursts = 0;
    while (R.total > 0 && bursts < 8) {
      if (govLeft <= 1200000) break;
      if (R.total > 8 && govLeft <= reserve) break;
      const before = R.total;
      const oc0 = opCount;
      mcFinish(R, 6000);
      charge(oc0);
      bursts++;
      dbg('mc burst dist=' + R.total + ' gov=' + govLeft);
      if (R.total === 0) break;
      if (R.total >= before) break; // plateaued burst: never buy another
      if (R.total > 8 && R.total > before - Math.max(1, (before * 0.2) | 0)) break;
    }
  };

  // Phase A: plain BP (the proven basin for most draws).
  let oc = opCount;
  const bpA = solveBP(p, rowDFA, colDFA, 90, 0.5);
  charge(oc);
  let g = runBasin(bpA.grid, 'bp');
  if (g) return g;

  // Phase B: damping-0.3 variant BP (a different basin; won set-S i009
  // and set-Q i009 — its seeds close instances the main basin cannot).
  // It is a single cheap basin, so it always runs when affordable; the
  // expensive RBP ensemble below is what gets gated on basin quality.
  if (govLeft > 1800000) {
    oc = opCount;
    const bpB = solveBP(p, rowDFA, colDFA, 90, 0.3);
    charge(oc);
    g = runBasin(bpB.grid, 'vbp');
    if (g) return g;
  }

  // Phase C1: the single best RBP variant runs BEFORE the expensive
  // seed ladders — it is cheaper (~0.9M gov) than one seed4 exhaustion
  // (~4.4M) and on set-S i008 it is the whole rescue (dist 16 -> 4),
  // while on set-Q i009 it costs little enough that both seed4
  // attempts still fit after it.
  if (govLeft > 3000000) {
    oc = opCount;
    const rb = solveRBP(p, rowDFA, colDFA, 10, 10, 0.3, 0.55);
    charge(oc);
    if (rb.grid) {
      g = runBasin(rb.grid, 'rbp');
      if (g) return g;
    }
  }

  // Phase M (early): ONE 6k-step MC probe burst from the best basin
  // before the seed ladders. The burst is a measurement, not an
  // investment: only a >= 40% distance cut (X-i008: 12 -> 4) earns the
  // closer ladder from the MC grid. A shallow cut (Q-i009: 14 -> 12)
  // spends ~0.95M and stops — Q-i009's win needs nearly the whole
  // 10M cap for its two seed4 attempts (basins 2.4M + exhaust 4.4M +
  // winning seed 2.9M), so any larger early spend starves it.
  if (bestGrid && bestTotal >= 2 && govLeft > 3500000) {
    const R = makeRepair(p, bestGrid);
    const before = R.total;
    oc = opCount;
    mcFinish(R, 6000);
    charge(oc);
    dbg('mc probe dist=' + R.total + ' gov=' + govLeft);
    if (R.total === 0) return R.grid;
    if (R.total > 0) polish(R, 10);
    noteGrid(R.grid, R.total);
    if (before - R.total >= Math.max(2, before * 0.4) && govLeft > 800000) {
      g = closersMid(R);
      if (g) return g;
    }
  }

  // Phase D: full closers from every closer-range candidate basin
  // BEFORE the rest of the RBP ensemble and min-conflicts (the closers
  // are the proven winners at distance <= 20 and must not be starved).
  g = phaseD();
  if (g) return g;

  // Phase C: reinforced-BP ensemble. Reinforcement is the only basin
  // generator that moves the BP-hostile draws (post-descent 24-46 where
  // plain BP sits at 88-166); variants trade damping/gamma/schedule.
  const rbpVariants = [
    [0.5, 0.35, 14, 8], [0.3, 0.9, 8, 12], [0.5, 0.55, 10, 10],
    [0.4, 0.8, 8, 12],
  ];
  for (const [damp, gamma, rounds, itersPer] of rbpVariants) {
    if (govLeft < 3000000) break;
    oc = opCount;
    const rb = solveRBP(p, rowDFA, colDFA, rounds, itersPer, damp, gamma);
    charge(oc);
    if (!rb.grid) continue;
    g = runBasin(rb.grid, 'rbp');
    if (g) return g;
  }

  g = phaseD();
  if (g) return g;

  if (bestGrid && bestTotal >= 2 && govLeft > 2000000) {
    const R = makeRepair(p, bestGrid);
    mcAdaptive(R, 1200000);
    dbg('mc-late dist=' + R.total + ' gov=' + govLeft);
    if (R.total === 0) return R.grid;
    if (R.total > 0) polish(R, 10);
    noteGrid(R.grid, R.total);
    if (govLeft > 800000) {
      g = closersMid(R);
      if (g) return g;
      g = seed10FromBest();
      if (g) return g;
    }
  }

  // Phase E: remaining RBP variants while the governor is still healthy.
  const rbpLate = [[0.6, 0.5, 10, 10], [0.4, 0.55, 20, 6], [0.5, 0.7, 6, 16]];
  for (const [damp, gamma, rounds, itersPer] of rbpLate) {
    if (govLeft < 3500000 || bestTotal <= 20) break;
    oc = opCount;
    const rb = solveRBP(p, rowDFA, colDFA, rounds, itersPer, damp, gamma);
    charge(oc);
    if (!rb.grid) continue;
    g = runBasin(rb.grid, 'rbpL');
    if (g) return g;
    if (bestTotal <= 20 && govLeft > 800000) {
      const R = makeRepair(p, bestGrid);
      g = closersMid(R);
      if (g) return g;
    }
  }
  return null;
}

function to01(p, gridFE) {
  const out = new Uint8Array(p.width * p.height);
  for (let i = 0; i < out.length; i++) out[i] = gridFE[i] === FILLED ? 1 : 0;
  return out;
}

// ---------- I/O ----------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Work budget: one deterministic pool for the whole set (units are line
// solves / placement counts, never wall-clock time), with per-instance caps
// so no single puzzle can starve the rest; unused budget rolls over to
// later instances. Sized so a full set stays well inside the 60 s wall.
let pool = 1400000;
function capFor(p) {
  const side = Math.max(p.width, p.height);
  if (side <= 30) return 10000;
  if (side <= 50) return 650000;
  return 15000; // big puzzles are lottery tickets: kept cheap
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const t0 = Date.now();
  const limit = Math.max(0, Math.min(pool, capFor(p)));
  let { grid, work: w, nodes } = solvePuzzle(p, limit);
  pool = Math.max(0, pool - w);
  if (!grid) {
    const bp = bpPipeline(p);
    if (bp) grid = toFilledGrid(p, bp);
    if (process.env.MAKEFUN_DEBUG) console.error(id, 'bpPipeline', bp ? 'SOLVED' : 'failed');
  }
  const out = grid ?? new Uint8Array(p.width * p.height);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, out));
  if (process.env.MAKEFUN_DEBUG) console.error(id, `${p.width}x${p.height}`, grid ? 'SOLVED' : 'unsolved', 'work=' + w, 'nodes=' + nodes, 'poolLeft=' + pool, 'ms=' + (Date.now() - t0));
}
