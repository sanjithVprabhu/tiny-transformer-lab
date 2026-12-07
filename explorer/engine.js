// Tiny transformer engine in plain JavaScript: tokenizer, forward pass, backward pass, greedy decoding.
// Mirrors model.py exactly (same conventions: rows are tokens, W is (out, in), y = W x).
const Engine = (() => {
  const PAD = 0, BOS = 1, EOS = 2;

  function makeTokenizer(base, merges) {
    const vocab = ["<pad>", "<bos>", "<eos>", ...base, ...merges.map(m => m[0] + m[1])];
    const id = new Map(vocab.map((t, i) => [t, i]));
    const isDigit = ch => ch >= "0" && ch <= "9";
    function chunks(text) {
      const out = []; let cur = "";
      for (const ch of text) {
        if (isDigit(ch)) { if (cur) { out.push(cur); cur = ""; } out.push(ch); }
        else cur += ch;
      }
      if (cur) out.push(cur);
      return out;
    }
    function applyMerge(w, a, b) {
      const out = [];
      for (let i = 0; i < w.length; i++) {
        if (i + 1 < w.length && w[i] === a && w[i + 1] === b) { out.push(a + b); i++; }
        else out.push(w[i]);
      }
      return out;
    }
    function encodeChunk(c) {
      if (c.length === 1 && isDigit(c)) return { pieces: [c], steps: [] };
      let w = [...c]; const steps = [];
      merges.forEach(([a, b], k) => {
        const nw = applyMerge(w, a, b);
        if (nw.length !== w.length) steps.push({ merge: k, a, b, result: nw.slice() });
        w = nw;
      });
      return { pieces: w, steps };
    }
    function encode(text, bos, eos) {
      const ids = bos ? [BOS] : [];
      for (const c of chunks(text)) for (const t of encodeChunk(c).pieces) {
        if (!id.has(t)) throw new Error("unknown piece " + JSON.stringify(t));
        ids.push(id.get(t));
      }
      if (eos) ids.push(EOS);
      return ids;
    }
    const decode = ids => ids.filter(i => i > 2).map(i => vocab[i]).join("");
    return { vocab, id, chunks, encodeChunk, encode, decode };
  }

  // ---------------------------------------------------------------- math helpers
  const zeros = n => new Float64Array(n);
  function matvec(W, rows, cols, x) {           // y[r] = sum_c W[r,c] x[c]
    const y = zeros(rows);
    for (let r = 0; r < rows; r++) { let s = 0; const o = r * cols; for (let c = 0; c < cols; c++) s += W[o + c] * x[c]; y[r] = s; }
    return y;
  }
  function matTvec(W, rows, cols, g) {          // x[c] = sum_r W[r,c] g[r]   (gradient back through y = W x)
    const x = zeros(cols);
    for (let r = 0; r < rows; r++) { const o = r * cols, gr = g[r]; if (gr === 0) continue; for (let c = 0; c < cols; c++) x[c] += W[o + c] * gr; }
    return x;
  }
  function rms(x, eps) { let s = 0; for (const v of x) s += v * v; return Math.sqrt(s / x.length + eps); }
  function rmsnorm(x, g, eps) { const r = rms(x, eps); const y = zeros(x.length); for (let i = 0; i < x.length; i++) y[i] = x[i] / r * g[i]; return { y, r }; }
  function rmsnormBack(dy, x, g, r) {
    const d = x.length; let s = 0;
    for (let i = 0; i < d; i++) s += g[i] * dy[i] * x[i];
    const dx = zeros(d), dg = zeros(d);
    for (let i = 0; i < d; i++) { dx[i] = g[i] * dy[i] / r - x[i] * s / (d * r * r * r); dg[i] = dy[i] * x[i] / r; }
    return { dx, dg, s };
  }
  const sigmoid = z => 1 / (1 + Math.exp(-z));
  function speeds(dh, base) { const s = []; for (let i = 0; i < dh / 2; i++) s.push(Math.pow(base, -2 * i / dh)); return s; }
  function rope(v, pos, sp, sign = 1) {          // rotate pairs (0,1),(2,3)... by sign*pos*speed
    const out = zeros(v.length);
    for (let i = 0; i < v.length / 2; i++) {
      const a = sign * pos * sp[i], c = Math.cos(a), s = Math.sin(a), x0 = v[2 * i], x1 = v[2 * i + 1];
      out[2 * i] = x0 * c - x1 * s; out[2 * i + 1] = x0 * s + x1 * c;
    }
    return out;
  }
  const add = (a, b) => a.map((v, i) => v + b[i]);
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

  // ---------------------------------------------------------------- forward
  function forward(P, cfg, ids) {
    const { D, n_layers: L, n_heads: nh, H, eps, rope_base } = cfg, dh = D / nh, T = ids.length, V = P.Wout.rows;
    const sp = speeds(dh, rope_base);
    const c = { ids, T, sp, X0: ids.map(i => P.E.data.slice(i * D, (i + 1) * D)), layers: [] };
    let X = c.X0;
    for (let l = 0; l < L; l++) {
      const p = k => P[`${l}.${k}`];
      const lc = { Xin: X, n1: [], r1: [], Q: [], K: [], V: [], qr: [], kr: [], S: [], A: [], O: [], attn: [], Xmid: [],
                   n2: [], r2: [], gate: [], sig: [], silu: [], up: [], hid: [], ffn: [], Xout: [] };
      for (let t = 0; t < T; t++) {
        const n = rmsnorm(X[t], p("g1").data, eps); lc.n1.push(n.y); lc.r1.push(n.r);
        lc.Q.push(matvec(p("Wq").data, D, D, n.y)); lc.K.push(matvec(p("Wk").data, D, D, n.y)); lc.V.push(matvec(p("Wv").data, D, D, n.y));
      }
      for (let h = 0; h < nh; h++) {
        const qr = [], kr = [];
        for (let t = 0; t < T; t++) {
          qr.push(rope(lc.Q[t].slice(h * dh, (h + 1) * dh), t, sp));
          kr.push(rope(lc.K[t].slice(h * dh, (h + 1) * dh), t, sp));
        }
        lc.qr.push(qr); lc.kr.push(kr);
        const S = [], A = [];
        for (let t = 0; t < T; t++) {
          const row = zeros(T).fill(-Infinity); let m = -Infinity;
          for (let s = 0; s <= t; s++) { row[s] = dot(qr[t], kr[s]) / Math.sqrt(dh); m = Math.max(m, row[s]); }
          const a = zeros(T); let z = 0;
          for (let s = 0; s <= t; s++) { a[s] = Math.exp(row[s] - m); z += a[s]; }
          for (let s = 0; s <= t; s++) a[s] /= z;
          S.push(row); A.push(a);
        }
        lc.S.push(S); lc.A.push(A);
      }
      for (let t = 0; t < T; t++) {
        const O = zeros(D);
        for (let h = 0; h < nh; h++) for (let s = 0; s <= t; s++) {
          const a = lc.A[h][t][s]; for (let j = 0; j < dh; j++) O[h * dh + j] += a * lc.V[s][h * dh + j];
        }
        lc.O.push(O);
        const at = matvec(p("Wo").data, D, D, O); lc.attn.push(at);
        const xm = add(X[t], at); lc.Xmid.push(xm);
        const n = rmsnorm(xm, p("g2").data, eps); lc.n2.push(n.y); lc.r2.push(n.r);
        const g = matvec(p("Wg").data, H, D, n.y), u = matvec(p("Wu").data, H, D, n.y);
        const sg = g.map(sigmoid), si = g.map((v, k) => v * sg[k]), hd = si.map((v, k) => v * u[k]);
        lc.gate.push(g); lc.sig.push(sg); lc.silu.push(si); lc.up.push(u); lc.hid.push(hd);
        const f = matvec(p("Wd").data, D, H, hd); lc.ffn.push(f); lc.Xout.push(add(xm, f));
      }
      c.layers.push(lc); X = lc.Xout;
    }
    c.XL = X; c.nf = []; c.rf = []; c.logits = []; c.p = [];
    for (let t = 0; t < T; t++) {
      const n = rmsnorm(X[t], P.gf.data, eps); c.nf.push(n.y); c.rf.push(n.r);
      const z = matvec(P.Wout.data, V, D, n.y); c.logits.push(z);
      const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
      c.p.push(e.map(v => v / s));
    }
    return c;
  }

  // ---------------------------------------------------------------- loss + backward
  // targets[t] = token to predict at position t; mask[t] = 1 if that position counts in the loss.
  function backward(P, cfg, c, targets, mask) {
    const { D, n_layers: L, n_heads: nh, H } = cfg, dh = D / nh, T = c.T, V = P.Wout.rows;
    const N = mask.reduce((a, b) => a + b, 0) || 1;
    const G = {}; for (const k in P) G[k] = zeros(P[k].data.length);
    const b = { dlogits: [], dnf: [], dXL: [], layers: [] };
    let loss = 0;
    for (let t = 0; t < T; t++) {
      const dz = zeros(V);
      if (mask[t]) { loss -= Math.log(c.p[t][targets[t]]) / N; for (let w = 0; w < V; w++) dz[w] = (c.p[t][w] - (w === targets[t] ? 1 : 0)) / N; }
      b.dlogits.push(dz);
      for (let w = 0; w < V; w++) if (dz[w]) for (let i = 0; i < D; i++) G.Wout[w * D + i] += dz[w] * c.nf[t][i];
      const dnf = matTvec(P.Wout.data, V, D, dz); b.dnf.push(dnf);
      const r = rmsnormBack(dnf, c.XL[t], P.gf.data, c.rf[t]); b.dXL.push(r.dx);
      for (let i = 0; i < D; i++) G.gf[i] += r.dg[i];
    }
    let dX = b.dXL;
    for (let l = L - 1; l >= 0; l--) {
      const p = k => P[`${l}.${k}`], gk = k => G[`${l}.${k}`], lc = c.layers[l];
      const a = { dXout: dX, dhid: [], dgate: [], dup: [], dn2: [], dXmid: [], dO: [], dA: [], dS: [], dqr: [], dkr: [], dQ: [], dK: [], dV: [], dn1: [], dXin: [] };
      for (let t = 0; t < T; t++) {
        const df = dX[t];
        for (let j = 0; j < D; j++) if (df[j]) for (let k = 0; k < H; k++) gk("Wd")[j * H + k] += df[j] * lc.hid[t][k];
        const dhid = matTvec(p("Wd").data, D, H, df);
        const dsilu = dhid.map((v, k) => v * lc.up[t][k]), dup = dhid.map((v, k) => v * lc.silu[t][k]);
        const dgate = dsilu.map((v, k) => v * lc.sig[t][k] * (1 + lc.gate[t][k] * (1 - lc.sig[t][k])));
        for (let k = 0; k < H; k++) for (let i = 0; i < D; i++) { gk("Wg")[k * D + i] += dgate[k] * lc.n2[t][i]; gk("Wu")[k * D + i] += dup[k] * lc.n2[t][i]; }
        const dn2 = add(matTvec(p("Wg").data, H, D, dgate), matTvec(p("Wu").data, H, D, dup));
        const r = rmsnormBack(dn2, lc.Xmid[t], p("g2").data, lc.r2[t]);
        for (let i = 0; i < D; i++) gk("g2")[i] += r.dg[i];
        a.dhid.push(dhid); a.dgate.push(dgate); a.dup.push(dup); a.dn2.push(dn2); a.dXmid.push(add(df, r.dx));
      }
      for (let t = 0; t < T; t++) {
        const dat = a.dXmid[t];
        for (let j = 0; j < D; j++) if (dat[j]) for (let i = 0; i < D; i++) gk("Wo")[j * D + i] += dat[j] * lc.O[t][i];
        a.dO.push(matTvec(p("Wo").data, D, D, dat));
      }
      const dQ = [...Array(T)].map(() => zeros(D)), dK = [...Array(T)].map(() => zeros(D)), dVv = [...Array(T)].map(() => zeros(D));
      for (let h = 0; h < nh; h++) {
        const dA = [], dS = [], dqr = [...Array(T)].map(() => zeros(dh)), dkr = [...Array(T)].map(() => zeros(dh));
        for (let t = 0; t < T; t++) {
          const dOh = a.dO[t].slice(h * dh, (h + 1) * dh), A = lc.A[h][t];
          const dA_t = zeros(T); let sAdA = 0;
          for (let s = 0; s <= t; s++) {
            dA_t[s] = dot(dOh, lc.V[s].slice(h * dh, (h + 1) * dh)); sAdA += A[s] * dA_t[s];
            for (let j = 0; j < dh; j++) dVv[s][h * dh + j] += A[s] * dOh[j];
          }
          const dS_t = zeros(T);
          for (let s = 0; s <= t; s++) {
            dS_t[s] = A[s] * (dA_t[s] - sAdA);
            const draw = dS_t[s] / Math.sqrt(dh);
            for (let j = 0; j < dh; j++) { dqr[t][j] += draw * lc.kr[h][s][j]; dkr[s][j] += draw * lc.qr[h][t][j]; }
          }
          dA.push(dA_t); dS.push(dS_t);
        }
        for (let t = 0; t < T; t++) {
          const q = rope(dqr[t], t, c.sp, -1), k = rope(dkr[t], t, c.sp, -1);
          for (let j = 0; j < dh; j++) { dQ[t][h * dh + j] = q[j]; dK[t][h * dh + j] = k[j]; }
        }
        a.dA.push(dA); a.dS.push(dS); a.dqr.push(dqr); a.dkr.push(dkr);
      }
      a.dQ = dQ; a.dK = dK; a.dV = dVv;
      const nextdX = [];
      for (let t = 0; t < T; t++) {
        for (let j = 0; j < D; j++) for (let i = 0; i < D; i++) {
          const n = lc.n1[t][i];
          gk("Wq")[j * D + i] += dQ[t][j] * n; gk("Wk")[j * D + i] += dK[t][j] * n; gk("Wv")[j * D + i] += dVv[t][j] * n;
        }
        const dn1 = add(add(matTvec(p("Wq").data, D, D, dQ[t]), matTvec(p("Wk").data, D, D, dK[t])), matTvec(p("Wv").data, D, D, dVv[t]));
        const r = rmsnormBack(dn1, lc.Xin[t], p("g1").data, lc.r1[t]);
        for (let i = 0; i < D; i++) gk("g1")[i] += r.dg[i];
        a.dn1.push(dn1); nextdX.push(add(a.dXmid[t], r.dx));
      }
      a.dXin = nextdX; b.layers[l] = a; dX = nextdX;
    }
    b.dX0 = dX;
    for (let t = 0; t < T; t++) for (let i = 0; i < D; i++) G.E[c.ids[t] * D + i] += dX[t][i];
    return { loss, G, b };
  }

  function greedy(P, cfg, promptIds, maxNew) {
    const ids = promptIds.slice();
    for (let k = 0; k < maxNew; k++) {
      const c = forward(P, cfg, ids), p = c.p[ids.length - 1];
      let best = 0; for (let w = 1; w < p.length; w++) if (p[w] > p[best]) best = w;
      ids.push(best); if (best === EOS) break;
    }
    return ids;
  }

  function loadParams(stage, shapes) {
    const P = {};
    for (const k in shapes) P[k] = { data: Float64Array.from(stage[k]), rows: shapes[k][0], cols: shapes[k][1] || 1 };
    return P;
  }

  return { PAD, BOS, EOS, makeTokenizer, forward, backward, greedy, loadParams, speeds, rope, sigmoid, rms, matvec };
})();
if (typeof module !== "undefined") module.exports = Engine;
