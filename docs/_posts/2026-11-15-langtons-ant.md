---
layout: post
title: "Langton's Ant – The Highway Conjecture for Three Black Cells"
date: 2026-12-10
author: ZukSkyWalker
excerpt: "We claim a proof that from every pattern with three black cells, placed anywhere, Langton's ant ends on the highway. Lean proves that a finite list of checks is enough, and an enumeration passed every check."
---

> We claim a proof that from every pattern with three black cells, placed anywhere, Langton's ant ends on the highway. Lean proves that a finite list of checks is enough, and an enumeration passed every check.

**The proofs are public and can be checked.** The Lean 4 files and the programs are in one archive: [`langtons-ant-2026-12-14.zip`]({{ '/downloads/langtons-ant-2026-12-14.zip' | relative_url }}) (1 MB). Its file `proofs/langtons_ant/README.md` has the names of the theorems and the commands that check them.

---

## 1. The Problem

### 1.1 The Rules

Take an infinite sheet of graph paper. Every cell is either white or black. An ant sits on one cell and faces north, east, south or west. Time advances in steps, and each step does three things:

1. **Turn.** On a white cell, turn 90° right (clockwise). On a black cell, turn 90° left.
2. **Flip.** Change the color of the cell the ant is standing on.
3. **Move.** Step forward one cell.

Chris Langton introduced the rule in 1986.

### 1.2 Notation

- **Cells** are the points $z = (x, y)$ of $\mathbb{Z}^2$, with $y$ pointing north.
- A **coloring** $c$ gives every cell a value: $c(z) = 0$ for white, $c(z) = 1$ for black.
- The **ant** has a position $p \in \mathbb{Z}^2$ and a heading $d$, one of the unit vectors $N = (0, 1)$, $E = (1, 0)$, $S = (0, -1)$, $W = (-1, 0)$.

A **state** is a triple $(c, p, d)$. One step sends $(c, p, d)$ to a new state $(c^\prime, p^\prime, d^\prime)$:

$$
\begin{aligned}
\text{turn:} \quad & d' = \begin{cases} \mathrm{right}(d) & \text{if } c(p) = 0 \ \text{(white)} \\ \mathrm{left}(d) & \text{if } c(p) = 1 \ \text{(black)} \end{cases} \\
\text{flip:} \quad & c'(p) = 1 - c(p), \quad \text{all other cells unchanged} \\
\text{move:} \quad & p' = p + d'
\end{aligned}
$$

Here $\mathrm{right}$ rotates a heading by 90° clockwise ($N \to E \to S \to W \to N$) and $\mathrm{left}$ is its inverse.

We write $(c_t, p_t, d_t)$ for the state after $t$ steps, so $d_t$ is the heading with which the ant *arrived* at $p_t$.

Two kinds of starting states matter in this chapter:

- the **blank grid**: every cell white, the ant at the origin, facing north;
- a **finite configuration**: finitely many black cells anywhere, the ant anywhere, facing any way.

### 1.3 What the Simulation Shows

The figure shows the run from the blank grid. Black cells are drawn in blue, and the gold dot is the ant.

![Langton's ant from the blank grid: symmetry, chaos, highway]({{ '/plots/langton_three_acts.png' | relative_url }})

1. **Symmetry** (the first few hundred steps). At $t = 184$, $368$ and $472$ the ant is back on its starting cell and the picture is exactly point-symmetric.
2. **Chaos** (until step 9,976). The ant walks over 1,376 different cells and never gets further than 35 cells from the origin.
3. **Highway** (from step 9,976 on). The ant repeats a cycle of 104 steps. Every cycle leaves it in the same local situation, shifted two cells west and two cells south.

We say that the ant **ends on the highway** if from some step on its position repeats every 104 steps, shifted by two cells along each axis.

### 1.4 What Is Known and What Is New

| | Statement | Status |
|---|-------|--------|
| **A** | From any coloring whatsoever, the ant can never be confined to a bounded region. | Known: theorem of Bunimovich and Troubetzkoy (J. Stat. Phys. 67, 1992). Not used below. |
| **B** | From the blank grid, the ant is on the highway from step 9,976 on, forever. | Known: the argument is standard ([Gajardo, Lutfalla and Rao, 2025](https://arxiv.org/abs/2409.10124)). The example of Section 2.1. |
| **B1** | From every pattern with one black cell, and any starting cell and heading of the ant, the ant ends on the highway. | Known: theorem of [Ke (2026)](https://doi.org/10.5281/zenodo.22086967), with a proof checked in Lean. |
| **B2** | The same for every pattern with two black cells. | Known: proved by [imfinn (October 2026)](https://github.com/imfinn/langton-two-black), with a paper and Lean files. |
| **B3** | The same for every pattern with three black cells. | New here. A claim: a machine-assisted proof that nobody else has checked. Section 3. |
| **C** | From every finite configuration, with any number of black cells, the ant ends on the highway. | Open: the highway conjecture. Nobody has proved it. |

A, B, B1 and B2 are results of others. This chapter is about B3, which is the case of C with three black cells. C asks for every number of black cells, and it stays open. Section 2 has the two tools of the proof of B3, and Section 3 has the proof.

Part of B3 is in a preprint of [Blaumueller](https://doi.org/10.5281/zenodo.24661988) (November 2026): every pattern that fits in a square of 3 by 3 cells, wherever the square lies. A search on 10 December 2026 found nobody who claims three cells placed anywhere.

---

## 2. Two Tools

A certificate settles one pattern. A guard settles infinitely many patterns with one run.

### 2.1 The Certificate: One Pattern

**Highway Lemma.** Fix a time $t_0$ and a period $P \ge 1$. Let $v = p_{t_0+P} - p_{t_0}$ be the displacement over one period, and let $V$ be the set of cells the ant stands on during that period, at times $t_0, \dots, t_0 + P - 1$. Assume $v \neq 0$, and let $R$ be a set of cells with $R + v \subseteq R$ such that

- **(H1)** $d_{t_0+P} = d_{t_0}$ and $V \subseteq R$: after one period the ant has its old heading, and it never left $R$;
- **(H2)** $c_{t_0+P}(z + v) = c_{t_0}(z)$ for every $z \in R$: inside $R$, the world after one period is the old world shifted by $v$.

Then $p_{t+P} = p_t + v$ for all $t \ge t_0$.

Gajardo, Lutfalla and Rao (2025) define a highway as a pattern that reappears shifted after one period, note that it then repeats forever as long as the cells ahead are blank, and give the 104-step pattern of Langton's ant as their first example. The lemma is that argument in a form that a short program can check. Its proof is an induction over the periods, and it is in Lean as `highway_lemma`.

For the region $R$ we take the half-plane ahead of the ant, cut off just behind the cells it used during the period:

$$
R = \lbrace z : \langle z, v \rangle \ge a \rbrace, \qquad a = \min_{u \in V} \langle u, v \rangle
$$

Then $R + v \subseteq R$ holds because $\langle v, v \rangle$ is positive, and $V \subseteq R$ holds by the choice of $a$. What remains is the heading in (H1), and (H2). If only finitely many cells are black, (H2) is a comparison of two finite sets: writing $B_t$ for the set of black cells at time $t$, it says $(B_{t_0} \cap R) + v = B_{t_0+P} \cap (R + v)$. In code (this is `certify_highway` from `proofs/langtons_ant/scripts/langton.py`, without its docstring):

```python
def certify_highway(ant, period=104):
    probe = ant.copy()
    visited = []
    probe.run(period, visited)              # one period, on a copy
    vx = probe.pos[0] - ant.pos[0]
    vy = probe.pos[1] - ant.pos[1]
    if probe.heading != ant.heading or (vx, vy) == (0, 0):
        return None                         # (H1) fails
    # R = {z : <z, v> >= edge}
    edge = min(x * vx + y * vy for x, y in visited)
    before = {(x + vx, y + vy) for x, y in ant.black
              if x * vx + y * vy >= edge}
    after = {(x, y) for x, y in probe.black
             if (x - vx) * vx + (y - vy) * vy >= edge}
    return (vx, vy) if before == after else None    # (H2)
```

A run that reaches this certificate is a proof for its own starting pattern.

**Example: the blank grid.** Run the ant for $t_0 = 10504$ steps. It now stands at $(-26, -2)$, facing north, among 776 black cells. Run one more period of 104 steps. It faces north again, it has moved by $v = (-2, -2)$, and it has walked on 40 different cells. The half-plane is $R = \lbrace (x, y) : x + y \le -25 \rbrace$. Exactly 22 black cells lie in $R$ at time $t_0$, and shifting them by $v$ gives exactly the black cells of $R + v$ at time $t_0 + 104$. So (H1) and (H2) hold, and the Highway Lemma gives the highway for all $t \ge 10504$. At the earlier steps of the same run, $p_{t+104} - p_t$ agrees with $v$ down to $t = 9976$ and differs at $t = 9975$. This is statement B, and Lean has checked it under the name `blank_grid_highway`.

The figure below shows the certificate. Left: the 104 steps of one period, drawn from yellow (first step) to red (last step), and the half-plane $R$. Right: every cell where the world after one period differs from the shifted old world. All 796 of them lie behind the line. Inside $R$ there is none.

![The highway certificate: one period and the translation check]({{ '/plots/langton_highway_certificate.png' | relative_url }})

### 2.2 Guards: One Run, Infinitely Many Patterns

The certificate settles one pattern at a time, and there are infinitely many: already "the grid is white except for one black cell" is an infinite family, since the cell can be anywhere.

Put a single black cell far away, on the path of the highway of the blank grid. Until the ant reaches the cell, the run is the run of the blank grid: chaos, then highway. Then the ant hits the cell, something happens there, and in the end the ant leaves on a highway again.

Now move the cell one period further out along the road: two cells west and two cells south. The ant makes one more period of highway before it arrives. When it arrives, it finds exactly what it found before, two cells further west and south. So everything that happened at the cell happens again, shifted.

At least it does if the ant, after it has hit the cell, never comes back to the part of the picture that was not shifted. If it does come back, the two runs can differ: the way back is now longer by one period. But suppose the ant crosses the gap between the shifted part and the rest only on highways. Then the longer way back is just one more period of highway, and again nothing else changes.

- Cut the plane along a line across the road, in the white gap between the two parts of the pattern, and move everything beyond the line $n$ periods further out. Call the result the pattern *stretched* by $n$.
- A *guard* is a record of one run of the unstretched pattern. It lists every time the ant crosses the gap, and it checks that each crossing is one period of highway, 104 steps that move the ant by one period and carry the coloring along.

**Insertion Theorem.** *If a run has a guard and ends with a highway certificate, then for every $n$ the pattern stretched by $n$ ends on the highway too. Its run is the run that was tested, with $n$ more periods of highway at every crossing.*

So one run, tested once, proves the highway for a whole family of patterns, one for every $n$. The proof of the theorem is checked by a machine: it is written in the proof language Lean, whose small kernel accepts only complete proofs.

The two-cell proof of imfinn (October 2026) works by a method of the same kind. It is earlier than ours, and we did not know it when ours was written.

---

## 3. Three Black Cells

### 3.1 The Covering

A cell that the ant never visits does not matter. So we may take the black cells in the order in which the ant meets them, and ask where the next one can be.

1. *The first cell.* The ant of the blank grid visits 1,486 cells in its first 10,504 steps (the step of the certificate of Section 2.1), and after that 22 new cells in every period of its highway. A cell that is near, among the 1,486 or in the first 40 periods of the highway, is one pattern, and we run it: 2,366 single patterns. A cell further out lies in one of 22 positions within a period, and its distance is a number $n$. That gives 22 families, each with a guard.
2. *The second cell.* It lies on the path of an ant that has already met the first cell. If that pattern was a single one, the second cell is again near, or far out on a highway. If it was a family, the Insertion Theorem says where the ants of all its members walk, and the second cell is on one of these paths. Each case is a single pattern or a new family, now with up to two parts that can be moved.
3. *The third cell.* The same once more, behind every single pattern and every family of the second level. A cell that is met near the start gives single patterns. A cell that is met far out on a road gives a family, now with up to three parts that can be moved.

The lists come from the Insertion Theorem, which says where the ants of all members of a family walk, so no pattern is left to a search. A program finds a guard for every family and a highway certificate for every single pattern. Checks written in Lean then make the lists again and test every guard and every single pattern (Section 3.5).

The first two levels are the known results B1 and B2, and nothing in them is new. The proof cannot use B1 and B2 as they are stated: to list the places for the next cell it needs the path of the ant from every pattern, and they say only that the ant ends on the highway. So the covering goes through one and two black cells itself. In the Lean checks these two levels are 153,917 families and 4,768,340 single patterns, and they take about 17 minutes.

### 3.2 A Lane

A guard of Section 2.2 needs one thing from every family: between its far parts the ant must travel on highways. For one and two black cells the computation found that it always does. For three black cells it does not.

Take the three black cells

$$
(-26, 2), \qquad (-28, 0), \qquad (-23, 10),
$$

and move all three $n$ periods out along the highway of the blank grid, by $(-2n, -2n)$. The ant of the blank grid arrives on its highway, hits the cluster, and turns round. A single cell in the right place turns the ant round as well: in one of the 22 families of Section 3.1 it walks back on a second highway, beside its old trail.

This time it comes back *on its own trail*. It walks along the road it has just built, back toward the start, and changes it as it goes. This motion is periodic, with a period of 116 steps instead of 104, and it moves the ant by one period of the highway each time. It is a road, and it is not the highway. We call such a road a *lane*. The further out the cluster, the longer the way back: for $n = 0$ there is no lane yet, and every further period of distance adds one period of lane.

![Three black cells: out on the highway, back on a lane, out again]({{ '/plots/langton_three_cells_lane.png' | relative_url }})

The figure shows the run for $n = 30$. Every step of the ant is drawn as a short line: blue while it goes out on the highway of the blank grid, gold while it comes back on the lane, light blue on its last highway, and gray otherwise.

When the ant is back at the start, it moves irregularly there once more and then leaves on a highway to the north-west. For every $n$ this last highway begins at step $12{,}294 + 220n$: from then on $p_{t+104} = p_t + (-2, 2)$, and not at the step before. The number 220 is $104 + 116$: one more period of distance costs one period of highway on the way out and one period of lane on the way back.

The first cluster with a lane of 116 steps was found by [Ke](https://doi.org/10.5281/zenodo.23844674), with six black cells. Three are enough.

### 3.3 Guards That Allow Lanes

A guard of Section 2.2 lets the ant cross a gap only on a highway. A family with a guard of that kind can contain only finitely many of the patterns above. This is a theorem of Lean (`no_guard_104` in `NoGuard.lean`), for the guards that our checking program accepts; two computations in its proof were run as compiled code. So no finite collection of such families contains them all, and three black cells need other guards.

The repair is to allow lanes. A guard may let the ant cross a gap in a block of 116 steps, or of any length, as long as the block moves the ant by a whole number of periods and carries the coloring along. The Insertion Theorem holds for such guards as well, and so do its consequences. With them the family above is settled for every $n$, and so is the six-cell family of Ke. (The general statements are checked by the Lean kernel, and the guard of each family is tested by a program that was run as compiled code.)

Some lanes move the ant by several periods of the highway in one period of their own. Then what the ant does depends on the distance of the far part *modulo* a number, and one family splits into several. For one pattern with three black cells, a cell and a pair further out, the run depends on the distance modulo 36. It can be settled at every distance, with thirteen families and a few hundred single runs for the near distances.

### 3.4 The Third Level, Carried Out

The third level of the covering was carried out between 23 November and 2 December 2026.

- **A guard for every family.** The program that finds guards of Section 2.2 settles most families. For 151,888 it finds no guard. Most of these have a lane, or two parts that move in opposite directions, and for every one of them a guard of the kind of Section 3.3 was found. The last 591 are of kinds that had not been seen before: a lane together with more than one part that can be moved. There the run depends on the distances modulo numbers up to 60, and a family has to be cut into classes. A third program puts their guards together from simpler ones, for all 591.
- **The single patterns.** The patterns in which all three cells are near, about seven billion of them, were all run, each to a highway certificate.

The covering does not need a list of all lanes. It finds the lanes that it needs as it goes through the families. For three cells it met finitely many kinds of families, and a guard was found for every family.

### 3.5 The Checks

The Lean theorem `three_black_cells_t`, which the Lean kernel has checked, says: if a finite list of checks all return true, then every pattern with at most three black cells ends on the highway. The checks make their own list of the cases and test every guard, so they take nothing on trust from the programs of Section 3.4.

Compiled programs ran the checks over 196 million families and seven billion single patterns, in 980 hours of one processor. Every check returned true.

Lean has since run the same checks itself, on other machines. `ThreeBlackCells.lean` has the theorem with no hypothesis, and its build was completed on 13 December 2026. There each check is evaluated by `native_decide`, which runs compiled code and records an axiom, 3,641 in all. This is outside the Lean kernel, as it is in the proofs for one and two black cells.

Lean has a judge for such a claim, `lake comparator`. It takes the statement from a file that one can trust, the proof from another file, and a list of the axioms that the proof may use, and it gives the proof to the kernel once more. The archive has these files, in `proofs/langtons_ant/lean/`. The statement is `Challenge.lean`: the theorem with `sorry` in the place of its proof, on top of `LangtonsAnt/Statement.lean`, which has every definition and imports nothing. The judge was run on 14 December 2026, and it said three things:

- With the 3,641 axioms in its list, next to the three standard axioms of Lean, it accepts the proof. The kernel has the statement from them. The judge permits an axiom only if the challenge has it, so for this run the challenge imports the checks too.
- With the three standard axioms alone it does not: it stops at an axiom of `native_decide`. The kernel has not evaluated the checks.
- It accepts `three_black_cells_t`, the theorem with the checks as hypotheses, with the three standard axioms alone.

So what the kernel has not checked is these 3,641 computations, and nothing else. Nobody has refereed the proof. That is why B3 is called a claim here. The README of the archive has the statement of the Lean theorem, the commands, and what the judge printed.
