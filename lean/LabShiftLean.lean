/-!
# LabShiftLean: Formal L5 Multi-Instrument Scheduling, Sweep-Line Equivalence & Dual-Regime Gates

Self-contained Lean 4.36.0 formalization for `labshift` (L5 Executive Scheduling Layer).
Every temporal quantity is represented in exact integer minutes (`Nat`) so all release,
deadline, capacity, `opId` uniqueness, mutual-exclusion, departure-first sweep-line pool
occupancy, greedy interval-lane assignment, biological `[min_wait, max_wait]` incubation
windows, mid-run fault rerouting guards, and day/night shift partitions are decidable with
zero floating-point drift.
-/
namespace LabShiftLean

/-- Structured violation emitted when a candidate schedule or shift slot breaks an L5 invariant. -/
structure RegimeViolation where
  rule   : String
  detail : String
  deriving DecidableEq, Repr

/-- Return the first failing check in an ordered list of `(holds, violation)` guards. -/
def firstViolation : List (Bool × RegimeViolation) → Option RegimeViolation
  | [] => none
  | (true, _) :: rest => firstViolation rest
  | (false, v) :: _ => some v

@[simp] theorem firstViolation_nil : firstViolation [] = none := rfl

@[simp] theorem firstViolation_cons (b : Bool) (v : RegimeViolation)
    (rest : List (Bool × RegimeViolation)) :
    firstViolation ((b, v) :: rest) = none ↔ b = true ∧ firstViolation rest = none := by
  cases b <;> simp [firstViolation]

theorem firstViolation_none_iff (checks : List (Bool × RegimeViolation)) :
    firstViolation checks = none ↔ ∀ p ∈ checks, p.1 = true := by
  induction checks with
  | nil => simp [firstViolation]
  | cons hd tl ih =>
    rcases hd with ⟨b, v⟩
    cases b with
    | false => simp [firstViolation]
    | true  => simp [firstViolation, ih]

/-! ## 1. Core Multi-Instrument Contended Schedule, `opId` Uniqueness & Incubation Windows -/

/-- A scheduled operation assigned to `(poolId, machineIdx)` over `[startMin, startMin + durMin)`. -/
structure ScheduledOp where
  opId        : Nat
  poolId      : Nat
  machineIdx  : Nat
  poolCap     : Nat
  startMin    : Nat
  durMin      : Nat
  releaseMin  : Nat
  deadlineMin : Nat
  deriving DecidableEq, Repr

def ScheduledOp.endMin (o : ScheduledOp) : Nat := o.startMin + o.durMin

/-- Coupled precedence and biological `[minWaitMin, maxWaitMin]` window between consecutive steps. -/
structure WaitLink where
  predEndMin   : Nat
  succStartMin : Nat
  minWaitMin   : Nat
  maxWaitMin   : Nat
  deriving DecidableEq, Repr

/-- Executable `opId` duplicate-freedom guard closing the `a.opId = b.opId` self-skip gap. -/
def hasUniqueOpIds : List ScheduledOp → Bool
  | [] => true
  | o :: rest => rest.all (fun x => decide (o.opId ≠ x.opId)) && hasUniqueOpIds rest

theorem hasUniqueOpIds_iff_pairwise (ops : List ScheduledOp) :
    hasUniqueOpIds ops = true ↔ List.Pairwise (· ≠ ·) (ops.map ScheduledOp.opId) := by
  induction ops with
  | nil => simp [hasUniqueOpIds]
  | cons o rest ih =>
    simp only [hasUniqueOpIds, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
      List.map_cons, List.pairwise_cons, List.mem_map]
    constructor
    · rintro ⟨hall, hrest⟩
      refine ⟨?_, ih.mp hrest⟩
      intro y hy
      rcases hy with ⟨x, hx, rfl⟩
      exact hall x hx
    · rintro ⟨hpair, hrest⟩
      refine ⟨?_, ih.mpr hrest⟩
      intro x hx
      exact hpair x.opId ⟨x, hx, rfl⟩

def opBoundsOK (o : ScheduledOp) : Bool :=
  decide (0 < o.durMin ∧ o.machineIdx < o.poolCap ∧
          o.releaseMin ≤ o.startMin ∧ o.endMin ≤ o.deadlineMin)

def waitLinkOK (w : WaitLink) : Bool :=
  decide (w.predEndMin + w.minWaitMin ≤ w.succStartMin ∧
          w.succStartMin ≤ w.predEndMin + w.maxWaitMin)

def pairDisjointOK (a b : ScheduledOp) : Bool :=
  decide (a.opId = b.opId ∨ a.poolId ≠ b.poolId ∨ a.machineIdx ≠ b.machineIdx ∨
          a.endMin ≤ b.startMin ∨ b.endMin ≤ a.startMin)

def allPairsDisjoint (ops : List ScheduledOp) : Bool :=
  ops.all (fun a => ops.all (fun b => pairDisjointOK a b))

/-- Propositional specification satisfied by every valid L5 multi-instrument schedule. -/
structure ScheduleOK (ops : List ScheduledOp) (links : List WaitLink) : Prop where
  uniqueOpIds  : hasUniqueOpIds ops = true
  boundsHold   : ∀ o ∈ ops, opBoundsOK o = true
  windowsHold  : ∀ w ∈ links, waitLinkOK w = true
  noCollisions : allPairsDisjoint ops = true

/-- Executable schedule verifier checking unique `opId`s, bounds, wait windows, and mutual exclusion. -/
def checkSchedule (ops : List ScheduledOp) (links : List WaitLink) : Option RegimeViolation :=
  firstViolation
    [ (hasUniqueOpIds ops,
        { rule := "duplicate_op_id",
          detail := "every scheduled operation must carry a unique opId" }),
      (ops.all opBoundsOK,
        { rule := "op_release_deadline_capacity",
          detail := "scheduled operation violates positive duration, pool capacity, release time, or deadline" }),
      (links.all waitLinkOK,
        { rule := "inter_step_wait_window",
          detail := "inter-step delay violates [min_wait, max_wait] incubation window" }),
      (allPairsDisjoint ops,
        { rule := "machine_mutual_exclusion",
          detail := "two distinct operations overlap on the same instrument instance" }) ]

/-- Soundness and completeness of `checkSchedule` with respect to `ScheduleOK`. -/
theorem checkSchedule_ok_iff (ops : List ScheduledOp) (links : List WaitLink) :
    checkSchedule ops links = none ↔ ScheduleOK ops links := by
  unfold checkSchedule
  simp only [firstViolation_cons, firstViolation_nil, and_true, List.all_eq_true]
  constructor
  · rintro ⟨h0, h1, h2, h3⟩; exact ⟨h0, h1, h2, h3⟩
  · rintro ⟨h0, h1, h2, h3⟩; exact ⟨h0, h1, h2, h3⟩

/-- Hard boundary theorem: Duplicate `opId` entries are always rejected by `checkSchedule`. -/
theorem duplicate_opId_rejected (pre mid suf : List ScheduledOp) (a b : ScheduledOp)
    (links : List WaitLink) (hdup : a.opId = b.opId) :
    checkSchedule (pre ++ (a :: (mid ++ b :: suf))) links ≠ none := by
  intro hok
  have huniq := ((checkSchedule_ok_iff _ links).mp hok).uniqueOpIds
  have hpw := (hasUniqueOpIds_iff_pairwise _).mp huniq
  rw [List.map_append, List.pairwise_append] at hpw
  rcases hpw with ⟨_, hpw_tail, _⟩
  rw [List.map_cons, List.pairwise_cons] at hpw_tail
  rcases hpw_tail with ⟨hhead, _⟩
  have hb_mem : b.opId ∈ List.map ScheduledOp.opId (mid ++ b :: suf) := by
    rw [List.map_append, List.mem_append]
    exact Or.inr (List.Mem.head _)
  exact hhead b.opId hb_mem hdup

/-- Hard boundary theorem: Any schedule with a missed `max_wait` incubation window is rejected. -/
theorem missed_incubation_window_rejected (ops : List ScheduledOp) (links : List WaitLink)
    (w : WaitLink) (hw : w ∈ links) (hover : w.predEndMin + w.maxWaitMin < w.succStartMin) :
    checkSchedule ops links ≠ none := by
  intro hok
  have hwin := ((checkSchedule_ok_iff ops links).mp hok).windowsHold w hw
  unfold waitLinkOK at hwin
  have _ := of_decide_eq_true hwin
  omega

/-- Hard boundary theorem: Any schedule starting a downstream step before `min_wait` elapses is rejected. -/
theorem premature_incubation_window_rejected (ops : List ScheduledOp) (links : List WaitLink)
    (w : WaitLink) (hw : w ∈ links) (hearly : w.succStartMin < w.predEndMin + w.minWaitMin) :
    checkSchedule ops links ≠ none := by
  intro hok
  have hwin := ((checkSchedule_ok_iff ops links).mp hok).windowsHold w hw
  unfold waitLinkOK at hwin
  have _ := of_decide_eq_true hwin
  omega

/-- Hard boundary theorem: Machine index exceeding `poolCap` is always rejected. -/
theorem over_capacity_machine_rejected (ops : List ScheduledOp) (links : List WaitLink)
    (o : ScheduledOp) (ho : o ∈ ops) (hcap : o.poolCap ≤ o.machineIdx) :
    checkSchedule ops links ≠ none := by
  intro hok
  have hb := ((checkSchedule_ok_iff ops links).mp hok).boundsHold o ho
  unfold opBoundsOK at hb
  have _ := of_decide_eq_true hb
  omega

/-- Hard boundary theorem: Two distinct overlapping operations on the same `(poolId, machineIdx)` are rejected. -/
theorem overlapping_same_machine_rejected (ops : List ScheduledOp) (links : List WaitLink)
    (a b : ScheduledOp) (ha : a ∈ ops) (hb : b ∈ ops)
    (hne : a.opId ≠ b.opId) (hpool : a.poolId = b.poolId) (hmach : a.machineIdx = b.machineIdx)
    (hover1 : b.startMin < a.endMin) (hover2 : a.startMin < b.endMin) :
    checkSchedule ops links ≠ none := by
  intro hok
  have hdis := ((checkSchedule_ok_iff ops links).mp hok).noCollisions
  unfold allPairsDisjoint at hdis
  rw [List.all_eq_true] at hdis
  have haDis := hdis a ha
  rw [List.all_eq_true] at haDis
  have hab := haDis b hb
  unfold pairDisjointOK at hab
  rcases of_decide_eq_true hab with hid | hp | hm | hle1 | hle2
  · exact hne hid
  · exact hp hpool
  · exact hm hmach
  · omega
  · omega

/-! ## 2. Discrete-Time Pool Occupancy & Departure-First Sweep-Line Equivalence -/

/-- Half-open interval membership `t ∈ [o.startMin, o.endMin)` on `poolId`. -/
def opActiveAt (poolId t : Nat) (o : ScheduledOp) : Bool :=
  decide (o.poolId = poolId ∧ o.startMin ≤ t ∧ t < o.endMin)

/-- Discrete-time concurrent occupancy on `poolId` at minute `t`. -/
def activeCount (poolId t : Nat) (ops : List ScheduledOp) : Nat :=
  (ops.filter (opActiveAt poolId t)).length

/-- Tight back-to-back handoff (`a.endMin ≤ b.startMin`, including `a.endMin = b.startMin`)
    never spikes discrete occupancy above `1` at any timestamp `t`. -/
theorem adjacent_handoff_activeCount_le_one (poolId t : Nat) (a b : ScheduledOp)
    (hhand : a.endMin ≤ b.startMin) :
    activeCount poolId t [a, b] ≤ 1 := by
  unfold activeCount opActiveAt
  by_cases ha : a.poolId = poolId ∧ a.startMin ≤ t ∧ t < a.endMin
  · have hb : ¬(b.poolId = poolId ∧ b.startMin ≤ t ∧ t < b.endMin) := by
      rcases ha with ⟨_, _, hta⟩
      intro ⟨_, htb, _⟩
      omega
    simp [ha, hb]
  · by_cases hb : b.poolId = poolId ∧ b.startMin ≤ t ∧ t < b.endMin <;> simp [ha, hb]

/-- Executable duplicate-free predicate on natural-number lists (for machine index pigeonhole). -/
def allDistinctNat : List Nat → Bool
  | [] => true
  | x :: xs => xs.all (fun y => decide (x ≠ y)) && allDistinctNat xs

private theorem allDistinctNat_filter (p : Nat → Bool) (xs : List Nat)
    (hd : allDistinctNat xs = true) :
    allDistinctNat (xs.filter p) = true := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp only [allDistinctNat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hd
    rcases hd with ⟨hne, hrest⟩
    cases hp : p x with
    | false =>
      simp [List.filter, hp, ih hrest]
    | true =>
      simp only [List.filter, hp, allDistinctNat, Bool.and_eq_true, List.all_eq_true,
        decide_eq_true_eq, List.mem_filter]
      exact ⟨fun y hy => hne y hy.1, ih hrest⟩

private theorem distinct_length_le_filter_ne_succ (v : Nat) (xs : List Nat)
    (hd : allDistinctNat xs = true) :
    xs.length ≤ (xs.filter (fun x => decide (x ≠ v))).length + 1 := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    simp only [allDistinctNat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hd
    rcases hd with ⟨hne, hrest⟩
    by_cases hxv : x = v
    · subst hxv
      have hkeep : rest.filter (fun y => decide (y ≠ x)) = rest := by
        rw [List.filter_eq_self]
        intro y hy
        simp only [decide_eq_true_eq]
        exact Ne.symm (hne y hy)
      have hx_false : decide (x ≠ x) = false := by simp
      simp only [List.filter, hx_false, List.length_cons]
      rw [hkeep]
      omega
    · have hih := ih hrest
      simp only [List.filter, decide_eq_true hxv, List.length_cons]
      omega

/-- Finite pigeonhole principle: duplicate-free `Nat` values strictly below `cap` have length `≤ cap`. -/
theorem distinct_lt_length_le (cap : Nat) :
    ∀ xs : List Nat, allDistinctNat xs = true → (∀ x ∈ xs, x < cap) → xs.length ≤ cap := by
  induction cap with
  | zero =>
    intro xs _ hlt
    cases xs with
    | nil => simp
    | cons x _ =>
      have hx := hlt x (List.Mem.head _)
      omega
  | succ c ih =>
    intro xs hd hlt
    have hys_dist : allDistinctNat (xs.filter (fun x => decide (x ≠ c))) = true :=
      allDistinctNat_filter _ xs hd
    have hys_lt : ∀ y ∈ xs.filter (fun x => decide (x ≠ c)), y < c := by
      intro y hy
      simp only [List.mem_filter, decide_eq_true_eq] at hy
      have h1 := hlt y hy.1
      omega
    have hys_len := ih (xs.filter (fun x => decide (x ≠ c))) hys_dist hys_lt
    have hstep := distinct_length_le_filter_ne_succ c xs hd
    omega

private theorem hasUniqueOpIds_filter (p : ScheduledOp → Bool) (ops : List ScheduledOp)
    (hu : hasUniqueOpIds ops = true) :
    hasUniqueOpIds (ops.filter p) = true := by
  induction ops with
  | nil => rfl
  | cons o rest ih =>
    simp only [hasUniqueOpIds, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hu
    rcases hu with ⟨hne, hrest⟩
    cases hp : p o with
    | false => simp [List.filter, hp, ih hrest]
    | true =>
      simp only [List.filter, hp, hasUniqueOpIds, Bool.and_eq_true, List.all_eq_true,
        decide_eq_true_eq, List.mem_filter]
      exact ⟨fun x hx => hne x hx.1, ih hrest⟩

private theorem allPairsDisjoint_sublist {sub ops : List ScheduledOp}
    (hsub : ∀ x ∈ sub, x ∈ ops) (hdis : allPairsDisjoint ops = true) :
    allPairsDisjoint sub = true := by
  unfold allPairsDisjoint at hdis ⊢
  rw [List.all_eq_true] at hdis ⊢
  intro a ha
  rw [List.all_eq_true]
  intro b hb
  have ha' := hdis a (hsub a ha)
  rw [List.all_eq_true] at ha'
  exact ha' b (hsub b hb)

private theorem active_machines_distinct (poolId t : Nat) (act : List ScheduledOp)
    (hu : hasUniqueOpIds act = true)
    (hdis : allPairsDisjoint act = true)
    (hact : ∀ o ∈ act, opActiveAt poolId t o = true) :
    allDistinctNat (act.map ScheduledOp.machineIdx) = true := by
  induction act with
  | nil => rfl
  | cons o rest ih =>
    simp only [hasUniqueOpIds, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hu
    rcases hu with ⟨hne, hrest⟩
    have hdis_rest : allPairsDisjoint rest = true :=
      allPairsDisjoint_sublist (fun x hx => List.Mem.tail _ hx) hdis
    have hact_rest : ∀ x ∈ rest, opActiveAt poolId t x = true :=
      fun x hx => hact x (List.Mem.tail _ hx)
    simp only [List.map_cons, allDistinctNat, Bool.and_eq_true, List.all_eq_true,
      decide_eq_true_eq, List.mem_map]
    refine ⟨?_, ih hrest hdis_rest hact_rest⟩
    intro m hm
    rcases hm with ⟨b, hb, rfl⟩
    unfold allPairsDisjoint at hdis
    rw [List.all_eq_true] at hdis
    have ho_dis := hdis o (List.Mem.head _)
    rw [List.all_eq_true] at ho_dis
    have hob := ho_dis b (List.Mem.tail _ hb)
    have ho_act := of_decide_eq_true (hact o (List.Mem.head _))
    have hb_act := of_decide_eq_true (hact b (List.Mem.tail _ hb))
    have hne_id := hne b hb
    unfold pairDisjointOK at hob
    rcases of_decide_eq_true hob with hid | hp | hm_ne | hle1 | hle2
    · exact absurd hid hne_id
    · exact absurd (ho_act.1.trans hb_act.1.symm) hp
    · exact hm_ne
    · omega
    · omega

/-- Every `ScheduleOK` schedule obeys `activeCount poolId t ops ≤ cap` at every discrete minute `t`. -/
theorem scheduleOK_implies_activeCount_le_poolCap (ops : List ScheduledOp) (links : List WaitLink)
    (poolId cap : Nat) (hok : ScheduleOK ops links)
    (hcap : ∀ o ∈ ops, o.poolId = poolId → o.poolCap ≤ cap) (t : Nat) :
    activeCount poolId t ops ≤ cap := by
  let act := ops.filter (opActiveAt poolId t)
  have hu_act : hasUniqueOpIds act = true :=
    hasUniqueOpIds_filter _ ops hok.uniqueOpIds
  have hdis_act : allPairsDisjoint act = true :=
    allPairsDisjoint_sublist (fun x hx => (List.mem_filter.mp hx).1) hok.noCollisions
  have hact_mem : ∀ o ∈ act, opActiveAt poolId t o = true :=
    fun o ho => (List.mem_filter.mp ho).2
  have hdist := active_machines_distinct poolId t act hu_act hdis_act hact_mem
  have hlt : ∀ m ∈ act.map ScheduledOp.machineIdx, m < cap := by
    intro m hm
    rcases List.mem_map.mp hm with ⟨o, ho, rfl⟩
    have ho_ops := (List.mem_filter.mp ho).1
    have ho_act := of_decide_eq_true (List.mem_filter.mp ho).2
    have hb := of_decide_eq_true (hok.boundsHold o ho_ops)
    have hc := hcap o ho_ops ho_act.1
    omega
  have hlen := distinct_lt_length_le cap (act.map ScheduledOp.machineIdx) hdist hlt
  simp only [List.length_map] at hlen
  exact hlen

/-- Sweep-line event (`isArrival = false` is departure `-1`; `isArrival = true` is arrival `+1`). -/
structure SweepEvent where
  time      : Nat
  isArrival : Bool
  deriving DecidableEq, Repr

def SweepEvent.delta (e : SweepEvent) : Int :=
  if e.isArrival then 1 else -1

/-- Departure-first ordering matching `checker.py`: `(end, -1)` strictly precedes `(start, +1)` at equal `t`. -/
def eventLe (a b : SweepEvent) : Bool :=
  decide (a.time < b.time ∨ (a.time = b.time ∧ (a.isArrival = false ∨ b.isArrival = true)))

theorem eventLe_total (a b : SweepEvent) : eventLe a b = true ∨ eventLe b a = true := by
  unfold eventLe
  by_cases hlt : a.time < b.time
  · left; exact decide_eq_true (Or.inl hlt)
  · by_cases hgt : b.time < a.time
    · right; exact decide_eq_true (Or.inl hgt)
    · have heq : a.time = b.time := by omega
      cases ha : a.isArrival <;> cases hb : b.isArrival
      · left; exact decide_eq_true (Or.inr ⟨heq, Or.inl rfl⟩)
      · left; exact decide_eq_true (Or.inr ⟨heq, Or.inl rfl⟩)
      · right; exact decide_eq_true (Or.inr ⟨heq.symm, Or.inl rfl⟩)
      · left; exact decide_eq_true (Or.inr ⟨heq, Or.inr rfl⟩)

theorem eventLe_trans {a b c : SweepEvent}
    (hab : eventLe a b = true) (hbc : eventLe b c = true) : eventLe a c = true := by
  unfold eventLe at hab hbc ⊢
  have h1 := of_decide_eq_true hab
  have h2 := of_decide_eq_true hbc
  apply decide_eq_true
  rcases h1 with hlt1 | ⟨heq1, harr1⟩
  · rcases h2 with hlt2 | ⟨heq2, _⟩
    · exact Or.inl (by omega)
    · exact Or.inl (by omega)
  · rcases h2 with hlt2 | ⟨heq2, harr2⟩
    · exact Or.inl (by omega)
    · refine Or.inr ⟨by omega, ?_⟩
      rcases harr1 with ha0 | hb1
      · exact Or.inl ha0
      · rcases harr2 with hb0 | hc1
        · rw [hb1] at hb0; cases hb0
        · exact Or.inr hc1

def insertEvent (e : SweepEvent) : List SweepEvent → List SweepEvent
  | [] => [e]
  | x :: xs => if eventLe e x then e :: x :: xs else x :: insertEvent e xs

def sortEvents : List SweepEvent → List SweepEvent
  | [] => []
  | e :: es => insertEvent e (sortEvents es)

def rawPoolEvents (poolId : Nat) : List ScheduledOp → List SweepEvent
  | [] => []
  | o :: rest =>
    if o.poolId == poolId && decide (0 < o.durMin) then
      { time := o.startMin, isArrival := true } ::
      { time := o.endMin, isArrival := false } ::
      rawPoolEvents poolId rest
    else
      rawPoolEvents poolId rest

def sweepRunOK (cap : Nat) (acc : Int) : List SweepEvent → Bool
  | [] => decide (acc ≤ (cap : Int))
  | e :: rest => decide (acc ≤ (cap : Int)) && sweepRunOK cap (acc + e.delta) rest

/-- Executable departure-first sweep-line pool capacity checker. -/
def sweepLinePoolOK (poolId cap : Nat) (ops : List ScheduledOp) : Bool :=
  sweepRunOK cap 0 (sortEvents (rawPoolEvents poolId ops))

def sumDeltas : List SweepEvent → Int
  | [] => 0
  | e :: es => e.delta + sumDeltas es

private theorem mem_insertEvent (x e : SweepEvent) (es : List SweepEvent) :
    x ∈ insertEvent e es ↔ x = e ∨ x ∈ es := by
  induction es with
  | nil => simp [insertEvent]
  | cons y ys ih =>
    unfold insertEvent
    split <;> simp [ih, or_left_comm]

private theorem insertEvent_pairwise (e : SweepEvent) (es : List SweepEvent)
    (hpw : List.Pairwise (fun a b => eventLe a b = true) es) :
    List.Pairwise (fun a b => eventLe a b = true) (insertEvent e es) := by
  induction es with
  | nil => simp [insertEvent]
  | cons y ys ih =>
    rw [List.pairwise_cons] at hpw
    rcases hpw with ⟨hy_all, hys_pw⟩
    unfold insertEvent
    split
    · next hey =>
      rw [List.pairwise_cons]
      refine ⟨?_, List.pairwise_cons.mpr ⟨hy_all, hys_pw⟩⟩
      intro z hz
      rcases List.mem_cons.mp hz with rfl | hzy
      · exact hey
      · exact eventLe_trans hey (hy_all z hzy)
    · next hnot =>
      have hye : eventLe y e = true := by
        rcases eventLe_total e y with h1 | h2
        · exact absurd h1 hnot
        · exact h2
      rw [List.pairwise_cons]
      refine ⟨?_, ih hys_pw⟩
      intro z hz
      rcases (mem_insertEvent z e ys).mp hz with rfl | hzy
      · exact hye
      · exact hy_all z hzy

private theorem sortEvents_pairwise (es : List SweepEvent) :
    List.Pairwise (fun a b => eventLe a b = true) (sortEvents es) := by
  induction es with
  | nil => simp [sortEvents]
  | cons e rest ih => exact insertEvent_pairwise e (sortEvents rest) ih

private theorem insertEvent_filter_sum (p : SweepEvent → Bool) (e : SweepEvent)
    (es : List SweepEvent) :
    sumDeltas ((insertEvent e es).filter p) =
      (if p e then e.delta else 0) + sumDeltas (es.filter p) := by
  induction es with
  | nil =>
    cases hp : p e <;> simp [insertEvent, List.filter, hp, sumDeltas]
  | cons y ys ih =>
    unfold insertEvent
    split
    · cases hp : p e <;> cases hpy : p y <;> simp [List.filter, hp, hpy, sumDeltas] <;> omega
    · cases hp : p e <;> cases hpy : p y <;> simp [List.filter, hp, hpy, sumDeltas, ih] <;> omega

private theorem sortEvents_filter_sum (p : SweepEvent → Bool) (es : List SweepEvent) :
    sumDeltas ((sortEvents es).filter p) = sumDeltas (es.filter p) := by
  induction es with
  | nil => rfl
  | cons e rest ih =>
    simp only [sortEvents, insertEvent_filter_sum, ih]
    cases hp : p e <;> simp [List.filter, hp, sumDeltas]

private theorem rawPoolEvents_filter_time_le_sum (poolId t : Nat) (ops : List ScheduledOp) :
    sumDeltas ((rawPoolEvents poolId ops).filter (fun e => decide (e.time ≤ t))) =
      (activeCount poolId t ops : Int) := by
  induction ops with
  | nil => rfl
  | cons o rest ih =>
    unfold activeCount at ih
    unfold rawPoolEvents activeCount
    by_cases hvalid : o.poolId = poolId ∧ 0 < o.durMin
    · rcases hvalid with ⟨hp, hdur⟩
      have hv_bool : (o.poolId == poolId && decide (0 < o.durMin)) = true := by
        simp [hp, hdur]
      simp only [hv_bool, ↓reduceIte]
      unfold ScheduledOp.endMin at *
      by_cases hs : o.startMin ≤ t
      · by_cases he : o.startMin + o.durMin ≤ t
        · have hact : opActiveAt poolId t o = false := by
            unfold opActiveAt ScheduledOp.endMin
            apply decide_eq_false
            intro ⟨_, _, hlt⟩
            omega
          simp only [List.filter, decide_eq_true hs, decide_eq_true he, hact,
            sumDeltas, SweepEvent.delta, ↓reduceIte, Bool.false_eq_true, ih]
          omega
        · have hact : opActiveAt poolId t o = true := by
            unfold opActiveAt ScheduledOp.endMin
            apply decide_eq_true
            exact ⟨hp, hs, by omega⟩
          simp only [List.filter, decide_eq_true hs, decide_eq_false he, hact,
            sumDeltas, SweepEvent.delta, ↓reduceIte, List.length_cons, ih]
          omega
      · have he : ¬(o.startMin + o.durMin ≤ t) := by omega
        have hact : opActiveAt poolId t o = false := by
          unfold opActiveAt
          apply decide_eq_false
          intro ⟨_, h1, _⟩
          exact hs h1
        simp only [List.filter, decide_eq_false hs, decide_eq_false he, hact, ih]
    · have hv_bool : (o.poolId == poolId && decide (0 < o.durMin)) = false := by
        cases h1 : (o.poolId == poolId) with
        | false => rfl
        | true =>
          simp only [beq_iff_eq] at h1
          simp only [Bool.true_and, decide_eq_false_iff_not]
          intro hdur
          exact hvalid ⟨h1, hdur⟩
      simp only [hv_bool, Bool.false_eq_true, ↓reduceIte, List.filter]
      have hact : opActiveAt poolId t o = false := by
        unfold opActiveAt ScheduledOp.endMin
        apply decide_eq_false
        intro ⟨hp, _, hlt⟩
        apply hvalid
        exact ⟨hp, by omega⟩
      simp only [hact, ih]

private theorem sweepRunOK_iff_takes (cap : Nat) (es : List SweepEvent) (acc : Int) :
    sweepRunOK cap acc es = true ↔
      ∀ k, k ≤ es.length → acc + sumDeltas (es.take k) ≤ (cap : Int) := by
  induction es generalizing acc with
  | nil =>
    simp only [sweepRunOK, decide_eq_true_eq, List.length_nil]
    constructor
    · intro h k hk
      have hk0 : k = 0 := by omega
      subst hk0
      simp [sumDeltas, h]
    · intro h
      have h0 := h 0 (Nat.le_refl 0)
      simpa [sumDeltas] using h0
  | cons e rest ih =>
    simp only [sweepRunOK, Bool.and_eq_true, decide_eq_true_eq, ih, List.length_cons]
    constructor
    · rintro ⟨h0, hrest⟩ k hk
      cases k with
      | zero => simpa [sumDeltas] using h0
      | succ k' =>
        have hk' : k' ≤ rest.length := by omega
        have hr := hrest k' hk'
        simp only [List.take_succ_cons, sumDeltas]
        omega
    · intro hall
      refine ⟨?_, ?_⟩
      · simpa [sumDeltas] using hall 0 (Nat.zero_le _)
      · intro k' hk'
        have hr := hall (k' + 1) (by omega)
        simp only [List.take_succ_cons, sumDeltas] at hr
        omega

private theorem eventLe_time_le {a b : SweepEvent} (h : eventLe a b = true) :
    a.time ≤ b.time := by
  rcases of_decide_eq_true h with hlt | ⟨heq, _⟩ <;> omega

private theorem sorted_filter_time_le_eq_take (t : Nat) (es : List SweepEvent)
    (hpw : List.Pairwise (fun a b => eventLe a b = true) es) :
    es.filter (fun x => decide (x.time ≤ t)) =
      es.take ((es.filter (fun x => decide (x.time ≤ t))).length) := by
  induction es with
  | nil => rfl
  | cons e rest ih =>
    rw [List.pairwise_cons] at hpw
    rcases hpw with ⟨he_all, hrest_pw⟩
    by_cases het : e.time ≤ t
    · simp only [List.filter, decide_eq_true het, List.length_cons, List.take_succ_cons]
      exact congrArg (e :: ·) (ih hrest_pw)
    · have hnone : rest.filter (fun x => decide (x.time ≤ t)) = [] := by
        rw [List.filter_eq_nil_iff]
        intro x hx
        simp only [decide_eq_true_eq]
        have hle := eventLe_time_le (he_all x hx)
        omega
      simp [List.filter, decide_eq_false het, hnone]

private theorem sorted_arrival_head_filter_nonneg (t : Nat) (rest : List SweepEvent)
    (hall : ∀ y ∈ rest, eventLe { time := t, isArrival := true } y = true) :
    0 ≤ sumDeltas (rest.filter (fun y => decide (y.time ≤ t))) := by
  induction rest with
  | nil => simp [sumDeltas]
  | cons y ys ih =>
    have hy := hall y (List.Mem.head _)
    have hys : ∀ z ∈ ys, eventLe { time := t, isArrival := true } z = true :=
      fun z hz => hall z (List.Mem.tail _ hz)
    by_cases hyt : y.time ≤ t
    · have hy_arr : y.isArrival = true := by
        have hy_dec := of_decide_eq_true hy
        dsimp only at hy_dec
        rcases hy_dec with hlt | ⟨_, h2⟩
        · omega
        · rcases h2 with hbad | hok
          · cases hbad
          · exact hok
      have hih := ih hys
      simp only [List.filter, decide_eq_true hyt, sumDeltas, SweepEvent.delta, hy_arr, ↓reduceIte]
      omega
    · simp only [List.filter, decide_eq_false hyt]
      exact ih hys

private theorem sorted_take_le_filter_at_some_event (es : List SweepEvent)
    (hpw : List.Pairwise (fun a b => eventLe a b = true) es) (k : Nat) (hk : k ≤ es.length) :
    sumDeltas (es.take k) ≤ 0 ∨
      ∃ x ∈ es, sumDeltas (es.take k) ≤ sumDeltas (es.filter (fun y => decide (y.time ≤ x.time))) := by
  induction es generalizing k with
  | nil => left; simp [sumDeltas]
  | cons e rest ih =>
    cases k with
    | zero => left; simp [sumDeltas]
    | succ k' =>
      rw [List.pairwise_cons] at hpw
      rcases hpw with ⟨he_all, hrest_pw⟩
      have hk' : k' ≤ rest.length := by
        simp only [List.length_cons] at hk
        omega
      rcases ih hrest_pw k' hk' with hneg | ⟨x, hx_mem, hx_le⟩
      · cases harr : e.isArrival with
        | false =>
          left
          simp only [List.take_succ_cons, sumDeltas, SweepEvent.delta, harr, Bool.false_eq_true, ↓reduceIte]
          omega
        | true =>
          right
          refine ⟨e, List.Mem.head _, ?_⟩
          have he_self : e = { time := e.time, isArrival := true } := by
            cases e; simp_all
          have hall' : ∀ y ∈ rest, eventLe { time := e.time, isArrival := true } y = true := by
            intro y hy
            rw [← he_self]
            exact he_all y hy
          have hnonneg := sorted_arrival_head_filter_nonneg e.time rest hall'
          simp only [List.take_succ_cons, List.filter, decide_eq_true (Nat.le_refl e.time),
            sumDeltas, SweepEvent.delta, harr, ↓reduceIte]
          omega
      · right
        refine ⟨x, List.Mem.tail _ hx_mem, ?_⟩
        have hex : e.time ≤ x.time := eventLe_time_le (he_all x hx_mem)
        simp only [List.take_succ_cons, List.filter, decide_eq_true hex, sumDeltas]
        omega

/-- Exact equivalence between the departure-first sweep-line checker `sweepLinePoolOK`
    and discrete-time half-open occupancy `∀ t, activeCount poolId t ops ≤ cap`. -/
theorem sweepLinePoolOK_iff_activeCount_le (poolId cap : Nat) (ops : List ScheduledOp) :
    sweepLinePoolOK poolId cap ops = true ↔ ∀ t : Nat, activeCount poolId t ops ≤ cap := by
  unfold sweepLinePoolOK
  have hpw : List.Pairwise (fun a b => eventLe a b = true) (sortEvents (rawPoolEvents poolId ops)) :=
    sortEvents_pairwise (rawPoolEvents poolId ops)
  rw [sweepRunOK_iff_takes cap (sortEvents (rawPoolEvents poolId ops)) 0]
  constructor
  · intro htakes t
    have hlen : ((sortEvents (rawPoolEvents poolId ops)).filter (fun x => decide (x.time ≤ t))).length ≤
        (sortEvents (rawPoolEvents poolId ops)).length :=
      List.length_filter_le _ _
    have hbound := htakes _ hlen
    have htake_eq := sorted_filter_time_le_eq_take t (sortEvents (rawPoolEvents poolId ops)) hpw
    rw [← htake_eq] at hbound
    have hsum1 := sortEvents_filter_sum (fun x => decide (x.time ≤ t)) (rawPoolEvents poolId ops)
    have hsum2 := rawPoolEvents_filter_time_le_sum poolId t ops
    omega
  · intro hall k hk
    rcases sorted_take_le_filter_at_some_event (sortEvents (rawPoolEvents poolId ops)) hpw k hk with
      hle0 | ⟨x, _, hx_le⟩
    · omega
    · have hsum1 := sortEvents_filter_sum (fun y => decide (y.time ≤ x.time)) (rawPoolEvents poolId ops)
      have hsum2 := rawPoolEvents_filter_time_le_sum poolId x.time ops
      have hact := hall x.time
      omega

/-! ## 3. Verified Greedy Pool-to-Lane Coloring Bridge (`PoolOp` -> `ScheduledOp`) -/

/-- `machineIdx`-free pool-scheduled operation mirroring `labshift.models.ScheduledOp`. -/
structure PoolOp where
  opId        : Nat
  poolId      : Nat
  poolCap     : Nat
  startMin    : Nat
  durMin      : Nat
  releaseMin  : Nat
  deadlineMin : Nat
  deriving DecidableEq, Repr

def PoolOp.endMin (p : PoolOp) : Nat := p.startMin + p.durMin

def poolOpBoundsOK (p : PoolOp) : Bool :=
  decide (0 < p.durMin ∧ 0 < p.poolCap ∧ p.releaseMin ≤ p.startMin ∧ p.endMin ≤ p.deadlineMin)

def hasUniquePoolOpIds : List PoolOp → Bool
  | [] => true
  | p :: rest => rest.all (fun q => decide (p.opId ≠ q.opId)) && hasUniquePoolOpIds rest

def laneFreeFor (poolId startMin endMin lane : Nat) (placed : List ScheduledOp) : Bool :=
  placed.all (fun o =>
    decide (o.poolId ≠ poolId ∨ o.machineIdx ≠ lane ∨ o.endMin ≤ startMin ∨ endMin ≤ o.startMin))

def findFreeLaneAux (poolId startMin endMin cap : Nat) (placed : List ScheduledOp) :
    Nat → Option Nat
  | 0 => none
  | rem + 1 =>
    if laneFreeFor poolId startMin endMin (cap - (rem + 1)) placed then
      some (cap - (rem + 1))
    else
      findFreeLaneAux poolId startMin endMin cap placed rem

def findFreeLane (p : PoolOp) (placed : List ScheduledOp) : Option Nat :=
  findFreeLaneAux p.poolId p.startMin p.endMin p.poolCap placed p.poolCap

def toScheduledOp (p : PoolOp) (lane : Nat) : ScheduledOp :=
  { opId := p.opId
    poolId := p.poolId
    machineIdx := lane
    poolCap := p.poolCap
    startMin := p.startMin
    durMin := p.durMin
    releaseMin := p.releaseMin
    deadlineMin := p.deadlineMin }

def assignPoolLanesAux (placed : List ScheduledOp) : List PoolOp → Option (List ScheduledOp)
  | [] => some placed.reverse
  | p :: rest =>
    match findFreeLane p placed with
    | none => none
    | some lane => assignPoolLanesAux (toScheduledOp p lane :: placed) rest

/-- Greedy interval-lane coloring assigning `machineIdx < poolCap` to `PoolOp`s. -/
def assignPoolLanes (pops : List PoolOp) : Option (List ScheduledOp) :=
  assignPoolLanesAux [] pops

private theorem findFreeLaneAux_sound (poolId startMin endMin cap : Nat)
    (placed : List ScheduledOp) (rem lane : Nat) (hrem : rem ≤ cap)
    (hres : findFreeLaneAux poolId startMin endMin cap placed rem = some lane) :
    lane < cap ∧ laneFreeFor poolId startMin endMin lane placed = true := by
  induction rem with
  | zero => simp [findFreeLaneAux] at hres
  | succ r ih =>
    unfold findFreeLaneAux at hres
    split at hres
    · next hfree =>
      simp only [Option.some.injEq] at hres
      subst hres
      exact ⟨by omega, hfree⟩
    · exact ih (by omega) hres

private theorem pairDisjointOK_symm (a b : ScheduledOp) :
    pairDisjointOK a b = true → pairDisjointOK b a = true := by
  intro h
  unfold pairDisjointOK at h ⊢
  apply decide_eq_true
  rcases of_decide_eq_true h with hid | hp | hm | h1 | h2
  · exact Or.inl hid.symm
  · exact Or.inr (Or.inl hp.symm)
  · exact Or.inr (Or.inr (Or.inl hm.symm))
  · exact Or.inr (Or.inr (Or.inr (Or.inr h1)))
  · exact Or.inr (Or.inr (Or.inr (Or.inl h2)))

private theorem allPairsDisjoint_cons (o : ScheduledOp) (placed : List ScheduledOp)
    (hdis : allPairsDisjoint placed = true)
    (hfree : laneFreeFor o.poolId o.startMin o.endMin o.machineIdx placed = true) :
    allPairsDisjoint (o :: placed) = true := by
  unfold allPairsDisjoint at hdis ⊢
  rw [List.all_eq_true] at hdis ⊢
  unfold laneFreeFor at hfree
  rw [List.all_eq_true] at hfree
  have hhead : ∀ x ∈ placed, pairDisjointOK o x = true := by
    intro x hx
    have hfx := of_decide_eq_true (hfree x hx)
    unfold pairDisjointOK
    apply decide_eq_true
    rcases hfx with hp | hm | h1 | h2
    · exact Or.inr (Or.inl hp.symm)
    · exact Or.inr (Or.inr (Or.inl hm.symm))
    · exact Or.inr (Or.inr (Or.inr (Or.inr h1)))
    · exact Or.inr (Or.inr (Or.inr (Or.inl h2)))
  intro a ha
  rw [List.all_eq_true]
  intro b hb
  rcases List.mem_cons.mp ha with rfl | ha_in
  · rcases List.mem_cons.mp hb with rfl | hb_in
    · unfold pairDisjointOK; exact decide_eq_true (Or.inl rfl)
    · exact hhead b hb_in
  · rcases List.mem_cons.mp hb with rfl | hb_in
    · exact pairDisjointOK_symm b a (hhead a ha_in)
    · have ha' := hdis a ha_in
      rw [List.all_eq_true] at ha'
      exact ha' b hb_in

private theorem hasUniqueOpIds_reverse (ops : List ScheduledOp)
    (hu : hasUniqueOpIds ops = true) :
    hasUniqueOpIds ops.reverse = true := by
  rw [hasUniqueOpIds_iff_pairwise] at hu ⊢
  rw [List.map_reverse, List.pairwise_reverse]
  exact List.Pairwise.imp (fun h => Ne.symm h) hu

private theorem allPairsDisjoint_reverse (ops : List ScheduledOp)
    (hdis : allPairsDisjoint ops = true) :
    allPairsDisjoint ops.reverse = true :=
  allPairsDisjoint_sublist (fun _ hx => List.mem_reverse.mp hx) hdis

private theorem assignPoolLanesAux_sound (pops : List PoolOp) (placed ops : List ScheduledOp)
    (hp_bounds : ∀ p ∈ pops, poolOpBoundsOK p = true)
    (hp_uniq : hasUniquePoolOpIds pops = true)
    (hcross : ∀ p ∈ pops, ∀ o ∈ placed, p.opId ≠ o.opId)
    (hpl_bounds : ∀ o ∈ placed, opBoundsOK o = true)
    (hpl_uniq : hasUniqueOpIds placed = true)
    (hpl_dis : allPairsDisjoint placed = true)
    (hassign : assignPoolLanesAux placed pops = some ops) :
    hasUniqueOpIds ops = true ∧ (∀ o ∈ ops, opBoundsOK o = true) ∧ allPairsDisjoint ops = true := by
  induction pops generalizing placed with
  | nil =>
    simp only [assignPoolLanesAux, Option.some.injEq] at hassign
    subst hassign
    refine ⟨hasUniqueOpIds_reverse placed hpl_uniq, ?_, allPairsDisjoint_reverse placed hpl_dis⟩
    intro o ho
    exact hpl_bounds o (List.mem_reverse.mp ho)
  | cons p rest ih =>
    unfold assignPoolLanesAux at hassign
    cases hlane : findFreeLane p placed with
    | none => simp [hlane] at hassign
    | some lane =>
      simp only [hlane] at hassign
      have ⟨hlane_lt, hlane_free⟩ :=
        findFreeLaneAux_sound p.poolId p.startMin p.endMin p.poolCap placed p.poolCap lane
          (Nat.le_refl _) hlane
      have hpb := of_decide_eq_true (hp_bounds p (List.Mem.head _))
      simp only [hasUniquePoolOpIds, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hp_uniq
      rcases hp_uniq with ⟨hp_ne_rest, hrest_uniq⟩
      let o_new := toScheduledOp p lane
      have ho_bounds : opBoundsOK o_new = true := by
        unfold opBoundsOK o_new toScheduledOp ScheduledOp.endMin PoolOp.endMin at *
        apply decide_eq_true
        exact ⟨hpb.1, hlane_lt, hpb.2.2.1, hpb.2.2.2⟩
      have hnew_uniq : hasUniqueOpIds (o_new :: placed) = true := by
        simp only [hasUniqueOpIds, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq]
        exact ⟨fun x hx => hcross p (List.Mem.head _) x hx, hpl_uniq⟩
      have hnew_dis : allPairsDisjoint (o_new :: placed) = true :=
        allPairsDisjoint_cons o_new placed hpl_dis hlane_free
      apply ih (o_new :: placed)
      · exact fun q hq => hp_bounds q (List.Mem.tail _ hq)
      · exact hrest_uniq
      · intro q hq x hx
        rcases List.mem_cons.mp hx with rfl | hx_pl
        · exact Ne.symm (hp_ne_rest q hq)
        · exact hcross q (List.Mem.tail _ hq) x hx_pl
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | hx_pl
        · exact ho_bounds
        · exact hpl_bounds x hx_pl
      · exact hnew_uniq
      · exact hnew_dis
      · exact hassign

/-- Soundness of the pool-to-lane bridge: any schedule colored by `assignPoolLanes` satisfies
    `ScheduleOK` and passes `checkSchedule = none`. -/
theorem assignPoolLanes_sound (pops : List PoolOp) (ops : List ScheduledOp) (links : List WaitLink)
    (hp_bounds : ∀ p ∈ pops, poolOpBoundsOK p = true)
    (hp_uniq : hasUniquePoolOpIds pops = true)
    (hw_ok : ∀ w ∈ links, waitLinkOK w = true)
    (hassign : assignPoolLanes pops = some ops) :
    ScheduleOK ops links ∧ checkSchedule ops links = none := by
  have ⟨huniq, hbounds, hdis⟩ :=
    assignPoolLanesAux_sound pops [] ops
      hp_bounds
      hp_uniq
      (fun _ _ _ ho => nomatch ho)
      (fun _ ho => nomatch ho)
      rfl
      rfl
      hassign
  have hok : ScheduleOK ops links := ⟨huniq, hbounds, hw_ok, hdis⟩
  exact ⟨hok, (checkSchedule_ok_iff ops links).mpr hok⟩

/-! ## 4. Idea #07: Rolling-Horizon Instrument Breakdown Contingency Gate -/

/-- Mid-run hardware breakdown event disabling `(faultPoolId, faultMachineIdx)` over `[faultMin, repairMin)`. -/
structure FaultEvent where
  faultPoolId     : Nat
  faultMachineIdx : Nat
  faultMin        : Nat
  repairMin       : Nat
  deriving DecidableEq, Repr

/-- An operation avoids the fault window if it uses another pool/unit, finishes by `faultMin`, or starts at `repairMin`. -/
def avoidsFaultWindow (f : FaultEvent) (o : ScheduledOp) : Bool :=
  decide (o.poolId ≠ f.faultPoolId ∨ o.machineIdx ≠ f.faultMachineIdx ∨
          o.endMin ≤ f.faultMin ∨ f.repairMin ≤ o.startMin)

def checkContingencySchedule (ops : List ScheduledOp) (links : List WaitLink)
    (f : FaultEvent) : Option RegimeViolation :=
  match checkSchedule ops links with
  | some v => some v
  | none =>
    firstViolation
      [ (ops.all (avoidsFaultWindow f),
          { rule := "faulted_machine_quarantine",
            detail := "repaired schedule assigns work to a faulted instrument inside [faultMin, repairMin)" }) ]

/-- Any operation overlapping `[faultMin, repairMin)` on the faulted unit is blocked by `checkContingencySchedule`. -/
theorem faulted_machine_post_fault_rejected (ops : List ScheduledOp) (links : List WaitLink)
    (f : FaultEvent) (o : ScheduledOp) (ho : o ∈ ops)
    (hpool : o.poolId = f.faultPoolId) (hmach : o.machineIdx = f.faultMachineIdx)
    (hafter : f.faultMin < o.endMin) (hbefore : o.startMin < f.repairMin) :
    checkContingencySchedule ops links f ≠ none := by
  intro hok
  unfold checkContingencySchedule at hok
  cases hbase : checkSchedule ops links with
  | some v => simp [hbase] at hok
  | none =>
    simp only [hbase, firstViolation_cons, firstViolation_nil, and_true, List.all_eq_true] at hok
    have havoid := hok o ho
    unfold avoidsFaultWindow at havoid
    rcases of_decide_eq_true havoid with hp | hm | he | hs
    · exact hp hpool
    · exact hm hmach
    · omega
    · omega

/-- Every accepted rolling-contingency repair guarantees `ScheduleOK` (including zero missed `max_wait` windows). -/
theorem contingency_schedule_preserves_windows (ops : List ScheduledOp) (links : List WaitLink)
    (f : FaultEvent) (hok : checkContingencySchedule ops links f = none) :
    ScheduleOK ops links ∧ ∀ o ∈ ops, avoidsFaultWindow f o = true := by
  unfold checkContingencySchedule at hok
  cases hbase : checkSchedule ops links with
  | some v => simp [hbase] at hok
  | none =>
    simp only [hbase, firstViolation_cons, firstViolation_nil, and_true, List.all_eq_true] at hok
    exact ⟨(checkSchedule_ok_iff ops links).mp hbase, hok⟩

/-! ## 5. Idea #08: Day/Night Dual-Regime Queue Partition Gate -/

/-- A scheduled protocol slot inside a 1440-minute diurnal cycle (`[0, 480)` attended day, `[480, 1440)` overnight). -/
structure DualRegimeSlot where
  startMinInDay       : Nat
  durMin              : Nat
  isFrontierException : Bool
  humanCosigned       : Bool
  leanCertified       : Bool
  deriving DecidableEq, Repr

def DualRegimeSlot.endMinInDay (s : DualRegimeSlot) : Nat := s.startMinInDay + s.durMin

/-- Daytime `[0, 480)` permits cosigned frontier runs; overnight `[480, 1440)` strictly requires Lean certification. -/
def checkDualRegimeSlot (s : DualRegimeSlot) : Option RegimeViolation :=
  firstViolation
    [ (decide (0 < s.durMin ∧ s.endMinInDay ≤ 1440),
        { rule := "diurnal_slot_bounds",
          detail := "protocol slot must have positive duration and fit within the 1440-minute day cycle" }),
      (decide (!s.isFrontierException ∨ (s.endMinInDay ≤ 480 ∧ s.humanCosigned = true)),
        { rule := "frontier_daytime_cosign_gate",
          detail := "frontier protocol must finish inside [0, 480) attended daytime window with human co-signature" }),
      (decide (s.isFrontierException ∨ s.leanCertified = true),
        { rule := "autonomous_requires_lean_cert",
          detail := "non-frontier autonomous or overnight run requires a verified Lean proof certificate" }) ]

/-- Any run extending into the `[480, 1440)` overnight shift (`480 < endMinInDay`) without `leanCertified = true` is rejected. -/
theorem unverified_overnight_run_rejected (s : DualRegimeSlot)
    (hnight : 480 < s.endMinInDay) (hunverified : s.leanCertified = false) :
    checkDualRegimeSlot s ≠ none := by
  intro hok
  unfold checkDualRegimeSlot at hok
  simp only [firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
  rcases hok with ⟨_, hfront, hcert⟩
  cases hf : s.isFrontierException with
  | true =>
    simp [hf] at hfront
    omega
  | false =>
    simp [hf, hunverified] at hcert

/-- Any frontier exception lacking human co-signature or spilling past minute 480 is rejected. -/
theorem unsigned_or_late_frontier_rejected (s : DualRegimeSlot)
    (hf : s.isFrontierException = true) (hbad : s.humanCosigned = false ∨ 480 < s.endMinInDay) :
    checkDualRegimeSlot s ≠ none := by
  intro hok
  unfold checkDualRegimeSlot at hok
  simp only [firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
  rcases hok with ⟨_, hfront, _⟩
  simp [hf] at hfront
  rcases hbad with hsig | hlate
  · rw [hsig] at hfront; simp at hfront
  · omega

/-! ## 6. Energetic Pool Lower Bound (#36) & Planted Witness Construction (#37) -/

/-- Planted witness inter-step transition: given `predEndMin + minWaitMin ≤ succStartMin`,
    setting `maxWaitMin := (succStartMin - predEndMin) + windowSlack` guarantees `waitLinkOK`. -/
def mkPlantedWaitLink (predEndMin succStartMin minWaitMin windowSlack : Nat) : WaitLink :=
  { predEndMin := predEndMin
    succStartMin := succStartMin
    minWaitMin := minWaitMin
    maxWaitMin := (succStartMin - predEndMin) + windowSlack }

theorem plantedWaitLink_ok (predEndMin succStartMin minWaitMin windowSlack : Nat)
    (hmin : predEndMin + minWaitMin ≤ succStartMin) :
    waitLinkOK (mkPlantedWaitLink predEndMin succStartMin minWaitMin windowSlack) = true := by
  unfold waitLinkOK mkPlantedWaitLink
  apply decide_eq_true
  dsimp only
  omega

/-- Two-step job chain lower bound: `release + dur1 + minWait + dur2 ≤ end2`. -/
theorem twoStepChain_makespan_lb (o1 o2 : ScheduledOp) (w : WaitLink)
    (hb1 : opBoundsOK o1 = true) (hw : waitLinkOK w = true)
    (hlink1 : w.predEndMin = o1.endMin) (hlink2 : w.succStartMin = o2.startMin) :
    o1.releaseMin + o1.durMin + w.minWaitMin + o2.durMin ≤ o2.endMin := by
  have h1 := of_decide_eq_true hb1
  have h2 := of_decide_eq_true hw
  unfold ScheduledOp.endMin at *
  omega

/-- Total processing work of `ops` assigned to `poolId`. -/
def poolWork (poolId : Nat) : List ScheduledOp → Nat
  | [] => 0
  | o :: rest => (if o.poolId == poolId then o.durMin else 0) + poolWork poolId rest

/-- Sum of `activeCount poolId t ops` across `[start, start + len)`. -/
def sumActiveRange (poolId start : Nat) (ops : List ScheduledOp) : Nat → Nat
  | 0 => 0
  | k + 1 => activeCount poolId (start + k) ops + sumActiveRange poolId start ops k

/-- Number of minutes in `[start, start + len)` during which single operation `o` is active on `poolId`. -/
def countOpInRange (poolId start : Nat) (o : ScheduledOp) : Nat → Nat
  | 0 => 0
  | k + 1 => (if opActiveAt poolId (start + k) o then 1 else 0) + countOpInRange poolId start o k

/-- Sum of `countOpInRange` across a list of scheduled operations. -/
def sumCountOps (poolId start len : Nat) : List ScheduledOp → Nat
  | [] => 0
  | o :: rest => countOpInRange poolId start o len + sumCountOps poolId start len rest

private theorem countOpInRange_ge_clipped (poolId start : Nat) (o : ScheduledOp)
    (hp : o.poolId = poolId) (hs : start ≤ o.startMin) (len : Nat) :
    (if o.endMin ≤ start + len then o.endMin else start + len) - o.startMin ≤
      countOpInRange poolId start o len := by
  induction len with
  | zero =>
    simp only [countOpInRange]
    split <;> omega
  | succ k ih =>
    simp only [countOpInRange]
    by_cases hact : o.startMin ≤ start + k ∧ start + k < o.endMin
    · have htrue : opActiveAt poolId (start + k) o = true := by
        unfold opActiveAt
        exact decide_eq_true ⟨hp, hact.1, hact.2⟩
      simp only [htrue, ↓reduceIte]
      split at ih <;> split <;> omega
    · have hfalse : opActiveAt poolId (start + k) o = false := by
        unfold opActiveAt
        apply decide_eq_false
        intro ⟨_, h1, h2⟩
        exact hact ⟨h1, h2⟩
      simp only [hfalse, Bool.false_eq_true, ↓reduceIte]
      split at ih <;> split <;> omega

private theorem dur_le_countOpInRange (poolId start len : Nat) (o : ScheduledOp)
    (hp : o.poolId = poolId) (hs : start ≤ o.startMin) (he : o.endMin ≤ start + len) :
    o.durMin ≤ countOpInRange poolId start o len := by
  have hclip := countOpInRange_ge_clipped poolId start o hp hs len
  simp only [he, ↓reduceIte] at hclip
  unfold ScheduledOp.endMin at hclip
  omega

private theorem sumCountOps_succ (poolId start k : Nat) (ops : List ScheduledOp) :
    sumCountOps poolId start (k + 1) ops =
      activeCount poolId (start + k) ops + sumCountOps poolId start k ops := by
  unfold activeCount
  induction ops with
  | nil => rfl
  | cons o rest ih =>
    simp only [sumCountOps, countOpInRange, List.filter]
    cases h : opActiveAt poolId (start + k) o
    · simp only [Bool.false_eq_true, ↓reduceIte]
      omega
    · simp only [↓reduceIte, List.length_cons]
      omega

private theorem sumCountOps_eq_sumActiveRange (poolId start len : Nat) (ops : List ScheduledOp) :
    sumCountOps poolId start len ops = sumActiveRange poolId start ops len := by
  induction len with
  | zero =>
    simp only [sumActiveRange]
    induction ops with
    | nil => rfl
    | cons o rest ih => simp [sumCountOps, countOpInRange, ih]
  | succ k ih =>
    rw [sumCountOps_succ, sumActiveRange, ih]

private theorem poolWork_le_sumCountOps (poolId start len : Nat) (ops : List ScheduledOp)
    (hwin : ∀ o ∈ ops, o.poolId = poolId → start ≤ o.startMin ∧ o.endMin ≤ start + len) :
    poolWork poolId ops ≤ sumCountOps poolId start len ops := by
  induction ops with
  | nil => simp [poolWork, sumCountOps]
  | cons o rest ih =>
    have hrest : ∀ x ∈ rest, x.poolId = poolId → start ≤ x.startMin ∧ x.endMin ≤ start + len :=
      fun x hx => hwin x (List.Mem.tail _ hx)
    have ih_val := ih hrest
    simp only [poolWork, sumCountOps]
    cases hp : (o.poolId == poolId) with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      omega
    | true =>
      have hpeq : o.poolId = poolId := beq_iff_eq.mp hp
      rcases hwin o (List.Mem.head _) hpeq with ⟨hs, he⟩
      have hdur := dur_le_countOpInRange poolId start len o hpeq hs he
      simp only [↓reduceIte]
      omega

private theorem sumActiveRange_le_cap_mul (poolId start cap len : Nat)
    (ops : List ScheduledOp) (links : List WaitLink)
    (hok : ScheduleOK ops links)
    (hcap : ∀ o ∈ ops, o.poolId = poolId → o.poolCap ≤ cap) :
    sumActiveRange poolId start ops len ≤ cap * len := by
  induction len with
  | zero => simp [sumActiveRange]
  | succ k ih =>
    simp only [sumActiveRange]
    have hact := scheduleOK_implies_activeCount_le_poolCap ops links poolId cap hok hcap (start + k)
    have hmul : cap * (k + 1) = cap * k + cap := Nat.mul_succ cap k
    omega

private theorem ceilDiv_le_of_le_mul (work cap span : Nat) (hcap : 0 < cap)
    (hle : work ≤ cap * span) :
    (work + cap - 1) / cap ≤ span := by
  rw [Nat.div_le_iff_le_mul_add_pred hcap]
  omega

/-- Jackson/Carlier Energetic Pool Lower Bound Soundness (#36):
    For any valid `ScheduleOK` schedule on `poolId` (capacity `cap > 0`) where every pool
    operation starts at `≥ rMin` and finishes with tail `≤ makespan - qMin` (`rMin + qMin ≤ makespan`),
    `rMin + ceil(poolWork / cap) + qMin ≤ makespan`. -/
theorem energeticPoolBound_le_makespan (ops : List ScheduledOp) (links : List WaitLink)
    (poolId cap rMin qMin makespan : Nat)
    (hcap_pos : 0 < cap)
    (hok : ScheduleOK ops links)
    (hcap : ∀ o ∈ ops, o.poolId = poolId → o.poolCap ≤ cap)
    (hrq : rMin + qMin ≤ makespan)
    (hheads_tails : ∀ o ∈ ops, o.poolId = poolId → rMin ≤ o.startMin ∧ o.endMin + qMin ≤ makespan) :
    rMin + (poolWork poolId ops + cap - 1) / cap + qMin ≤ makespan := by
  let span := makespan - rMin - qMin
  have hwin : ∀ o ∈ ops, o.poolId = poolId → rMin ≤ o.startMin ∧ o.endMin ≤ rMin + span := by
    intro o ho hp
    rcases hheads_tails o ho hp with ⟨hs, he⟩
    exact ⟨hs, by omega⟩
  have hw1 := poolWork_le_sumCountOps poolId rMin span ops hwin
  rw [sumCountOps_eq_sumActiveRange] at hw1
  have hw2 := sumActiveRange_le_cap_mul poolId rMin cap span ops links hok hcap
  have hwork_le : poolWork poolId ops ≤ cap * span := Nat.le_trans hw1 hw2
  have hceil := ceilDiv_le_of_le_mul (poolWork poolId ops) cap span hcap_pos hwork_le
  omega

/-! ## Compile-Time `#guard` Verification Witnesses -/

private def sampleOp1 : ScheduledOp :=
  { opId := 1, poolId := 0, machineIdx := 0, poolCap := 2,
    startMin := 0, durMin := 15, releaseMin := 0, deadlineMin := 60 }

private def sampleOp2 : ScheduledOp :=
  { opId := 2, poolId := 1, machineIdx := 0, poolCap := 2,
    startMin := 20, durMin := 10, releaseMin := 0, deadlineMin := 60 }

#guard (checkSchedule [sampleOp1, sampleOp2]
         [{ predEndMin := 15, succStartMin := 20, minWaitMin := 2, maxWaitMin := 8 }]).isNone == true

#guard (checkSchedule [sampleOp1, sampleOp2]
         [{ predEndMin := 15, succStartMin := 20, minWaitMin := 2, maxWaitMin := 3 }]).isSome == true

#guard (checkSchedule
         [sampleOp1, { sampleOp1 with opId := 3, startMin := 10 }] []).isSome == true

-- Duplicate opId collision reproducer (#31) is now rejected with rule "duplicate_op_id"
#guard (checkSchedule
         [ { sampleOp1 with opId := 1, poolCap := 1, startMin := 0, durMin := 15 },
           { sampleOp1 with opId := 1, poolCap := 1, startMin := 5, durMin := 15 } ] [])
       == some { rule := "duplicate_op_id",
                 detail := "every scheduled operation must carry a unique opId" }

-- Departure-first sweep-line accepts tight back-to-back handoff [0, 15) -> [15, 30) on cap=1
#guard sweepLinePoolOK 0 1
         [ { sampleOp1 with opId := 10, poolCap := 1, startMin := 0, durMin := 15 },
           { sampleOp1 with opId := 11, poolCap := 1, startMin := 15, durMin := 15 } ] == true

-- Departure-first sweep-line rejects overlapping [0, 15) and [14, 25) on cap=1
#guard sweepLinePoolOK 0 1
         [ { sampleOp1 with opId := 10, poolCap := 1, startMin := 0, durMin := 15 },
           { sampleOp1 with opId := 11, poolCap := 1, startMin := 14, durMin := 11 } ] == false

-- Greedy pool-to-lane bridge colors overlapping incubator runs onto lanes 0 and 1, then reuses lane 0
#guard (match assignPoolLanes
          [ { opId := 1, poolId := 1, poolCap := 2, startMin := 0, durMin := 10, releaseMin := 0, deadlineMin := 40 },
            { opId := 2, poolId := 1, poolCap := 2, startMin := 2, durMin := 10, releaseMin := 0, deadlineMin := 40 },
            { opId := 3, poolId := 1, poolCap := 2, startMin := 10, durMin := 10, releaseMin := 0, deadlineMin := 40 } ] with
        | some colored => (colored.map ScheduledOp.machineIdx == [0, 1, 0]) && (checkSchedule colored []).isNone
        | none => false) == true

#guard (checkContingencySchedule
         [sampleOp1, { sampleOp2 with machineIdx := 1 }]
         [{ predEndMin := 15, succStartMin := 20, minWaitMin := 2, maxWaitMin := 8 }]
         { faultPoolId := 1, faultMachineIdx := 0, faultMin := 12, repairMin := 120 }).isNone == true

#guard (checkContingencySchedule
         [sampleOp1, sampleOp2]
         [{ predEndMin := 15, succStartMin := 20, minWaitMin := 2, maxWaitMin := 8 }]
         { faultPoolId := 1, faultMachineIdx := 0, faultMin := 12, repairMin := 120 }).isSome == true

#guard (checkDualRegimeSlot
         { startMinInDay := 500, durMin := 180, isFrontierException := false,
           humanCosigned := false, leanCertified := true }).isNone == true

#guard (checkDualRegimeSlot
         { startMinInDay := 500, durMin := 180, isFrontierException := false,
           humanCosigned := false, leanCertified := false }).isSome == true

#guard (checkDualRegimeSlot
         { startMinInDay := 420, durMin := 90, isFrontierException := true,
           humanCosigned := true, leanCertified := false }).isSome == true

-- Planted witness link (#37) and energetic pool lower bound (#36) compile-time guards
#guard waitLinkOK (mkPlantedWaitLink 15 22 3 2) == true

#guard (let ops :=
          [ { opId := 1, poolId := 2, machineIdx := 0, poolCap := 2,
              startMin := 10, durMin := 15, releaseMin := 10, deadlineMin := 60 },
            { opId := 2, poolId := 2, machineIdx := 1, poolCap := 2,
              startMin := 12, durMin := 15, releaseMin := 10, deadlineMin := 60 },
            { opId := 3, poolId := 2, machineIdx := 0, poolCap := 2,
              startMin := 25, durMin := 15, releaseMin := 10, deadlineMin := 60 } ]
        let lb := 10 + (poolWork 2 ops + 2 - 1) / 2 + 5
        lb == 38 && lb ≤ 45) == true

/-! ## 7. FuzzyDBM: Slack-Preserving Workcell Schedule IR, `α`-Cuts & Native Protocol DSL (#55)

Represents wet-lab and Chemputer XDL operation durations (such as WLP-106
`"30 min [5 min .. overnight]"`) and causal precedence edge lags (`"Quickly"` / `"Immediately"`)
as exact scaled integer trapezoidal `FuzzyVal` intervals (`α ∈ [0, 1000]` permille).
Proves that `1`-cut core schedule targets lie inside the `0`-cut chemical validity support
envelope while preserving temporal slack for workcell contention resolution.
-/

/-- Closed integer interval `[lo, hi]` in exact integer seconds (`Int`). -/
@[ext]
structure Interval where
  lo : Int
  hi : Int
  deriving DecidableEq, Repr

def Interval.wf (iv : Interval) : Prop := iv.lo ≤ iv.hi

def Interval.mem (x : Int) (iv : Interval) : Prop := iv.lo ≤ x ∧ x ≤ iv.hi

def Interval.subsetB (a b : Interval) : Bool :=
  decide (b.lo ≤ a.lo ∧ a.hi ≤ b.hi)

def Interval.intersect (a b : Interval) : Option Interval :=
  if max a.lo b.lo ≤ min a.hi b.hi then
    some { lo := max a.lo b.lo, hi := min a.hi b.hi }
  else
    none

theorem Interval.intersect_none_disjoint {a b : Interval}
    (hnone : Interval.intersect a b = none) :
    ∀ x : Int, ¬(a.mem x ∧ b.mem x) := by
  unfold Interval.intersect at hnone
  split at hnone
  · contradiction
  · intro x ⟨hxa, hxb⟩
    simp only [Interval.mem] at hxa hxb
    omega

/-- Trapezoidal fuzzy temporal or physical quantity `⟨suppLo, coreLo, coreHi, suppHi⟩`:
    - `[coreLo, coreHi]` (`α = 1000` permille) is the canonical `1`-cut core target.
    - `[suppLo, suppHi]` (`α = 0` permille) is the full `0`-cut chemical validity envelope. -/
structure FuzzyVal where
  suppLo : Int
  coreLo : Int
  coreHi : Int
  suppHi : Int
  label  : String := "crisp"
  deriving DecidableEq, Repr

def FuzzyVal.wfB (q : FuzzyVal) : Bool :=
  decide (q.suppLo ≤ q.coreLo ∧ q.coreLo ≤ q.coreHi ∧ q.coreHi ≤ q.suppHi)

def FuzzyVal.crisp (v : Int) (lbl : String := "crisp") : FuzzyVal :=
  { suppLo := v, coreLo := v, coreHi := v, suppHi := v, label := lbl }

def FuzzyVal.withTol (v tol : Int) (lbl : String := "tol") : FuzzyVal :=
  let t := if 0 ≤ tol then tol else 0
  { suppLo := v - t, coreLo := v, coreHi := v, suppHi := v + t, label := lbl }

def FuzzyVal.coreInterval (q : FuzzyVal) : Interval :=
  { lo := q.coreLo, hi := q.coreHi }

def FuzzyVal.supportInterval (q : FuzzyVal) : Interval :=
  { lo := q.suppLo, hi := q.suppHi }

/-- Canonical defuzzification target: lower-midpoint of the `1`-cut core `(coreLo + coreHi) / 2`. -/
def FuzzyVal.defuzzCore (q : FuzzyVal) : Int :=
  (q.coreLo + q.coreHi) / 2

/-- Outward-rounded conservative integer `α`-cut for `α ∈ [0, 1000]` permille:
    `lo(α) = suppLo + ((coreLo - suppLo) * min α 1000) / 1000`
    `hi(α) = suppHi - ((suppHi - coreHi) * min α 1000) / 1000` -/
def FuzzyVal.alphaCut (q : FuzzyVal) (alphaPermille : Nat) : Interval :=
  { lo := q.suppLo + ((q.coreLo - q.suppLo) * min (alphaPermille : Int) 1000) / 1000
    hi := q.suppHi - ((q.suppHi - q.coreHi) * min (alphaPermille : Int) 1000) / 1000 }

theorem FuzzyVal.alphaCut_zero (q : FuzzyVal) :
    q.alphaCut 0 = q.supportInterval := by
  have hm0 : min ((0 : Nat) : Int) 1000 = 0 := by decide
  ext <;> simp only [FuzzyVal.alphaCut, FuzzyVal.supportInterval, hm0,
                     Int.mul_zero, Int.zero_ediv, Int.add_zero, Int.sub_zero]

theorem FuzzyVal.alphaCut_thousand (q : FuzzyVal) :
    q.alphaCut 1000 = q.coreInterval := by
  have h1 : ((q.coreLo - q.suppLo) * 1000) / 1000 = q.coreLo - q.suppLo :=
    Int.mul_ediv_cancel (q.coreLo - q.suppLo) (by decide)
  have h2 : ((q.suppHi - q.coreHi) * 1000) / 1000 = q.suppHi - q.coreHi :=
    Int.mul_ediv_cancel (q.suppHi - q.coreHi) (by decide)
  have hm : min ((1000 : Nat) : Int) 1000 = 1000 := by decide
  ext <;> simp only [FuzzyVal.alphaCut, FuzzyVal.coreInterval, hm, h1, h2] <;> omega

/-- Fundamental Antitone Nesting Theorem of `α`-cuts:
    Higher confidence `a2 ≥ a1` yields a nested sub-interval `[q]_{a2} ⊆ [q]_{a1}`. -/
theorem alphaCut_antitone (q : FuzzyVal) (hwf : q.wfB = true)
    {a1 a2 : Nat} (hle : a1 ≤ a2) :
    ∀ x : Int, (q.alphaCut a2).mem x → (q.alphaCut a1).mem x := by
  simp only [FuzzyVal.wfB, decide_eq_true_eq] at hwf
  intro x hx
  simp only [FuzzyVal.alphaCut, Interval.mem] at *
  have hmle : min (a1 : Int) 1000 ≤ min (a2 : Int) 1000 := by omega
  have hd1 : 0 ≤ q.coreLo - q.suppLo := by omega
  have hd2 : 0 ≤ q.suppHi - q.coreHi := by omega
  have hmul1 : (q.coreLo - q.suppLo) * min (a1 : Int) 1000 ≤
               (q.coreLo - q.suppLo) * min (a2 : Int) 1000 :=
    Int.mul_le_mul_of_nonneg_left hmle hd1
  have hmul2 : (q.suppHi - q.coreHi) * min (a1 : Int) 1000 ≤
               (q.suppHi - q.coreHi) * min (a2 : Int) 1000 :=
    Int.mul_le_mul_of_nonneg_left hmle hd2
  have hdiv1 : ((q.coreLo - q.suppLo) * min (a1 : Int) 1000) / 1000 ≤
               ((q.coreLo - q.suppLo) * min (a2 : Int) 1000) / 1000 :=
    Int.ediv_le_ediv (by decide) hmul1
  have hdiv2 : ((q.suppHi - q.coreHi) * min (a1 : Int) 1000) / 1000 ≤
               ((q.suppHi - q.coreHi) * min (a2 : Int) 1000) / 1000 :=
    Int.ediv_le_ediv (by decide) hmul2
  omega

theorem FuzzyVal.alphaCut_antitone (q : FuzzyVal) (hwf : q.wfB = true)
    {a1 a2 : Nat} (hle : a1 ≤ a2) :
    ∀ x : Int, (q.alphaCut a2).mem x → (q.alphaCut a1).mem x :=
  LabShiftLean.alphaCut_antitone q hwf hle

theorem alphaCut_hi_antitone (q : FuzzyVal) (hwf : q.wfB = true)
    {a1 a2 : Nat} (hle : a1 ≤ a2) :
    (q.alphaCut a2).hi ≤ (q.alphaCut a1).hi := by
  simp only [FuzzyVal.wfB, decide_eq_true_eq] at hwf
  simp only [FuzzyVal.alphaCut]
  have hmle : min (a1 : Int) 1000 ≤ min (a2 : Int) 1000 := by omega
  have hd2 : 0 ≤ q.suppHi - q.coreHi := by omega
  have hmul2 : (q.suppHi - q.coreHi) * min (a1 : Int) 1000 ≤
               (q.suppHi - q.coreHi) * min (a2 : Int) 1000 :=
    Int.mul_le_mul_of_nonneg_left hmle hd2
  have hdiv2 : ((q.suppHi - q.coreHi) * min (a1 : Int) 1000) / 1000 ≤
               ((q.suppHi - q.coreHi) * min (a2 : Int) 1000) / 1000 :=
    Int.ediv_le_ediv (by decide) hmul2
  omega

theorem FuzzyVal.defuzzCore_mem_core (q : FuzzyVal) (hwf : q.wfB = true) :
    q.coreInterval.mem q.defuzzCore := by
  simp only [FuzzyVal.wfB, decide_eq_true_eq] at hwf
  simp only [FuzzyVal.coreInterval, FuzzyVal.defuzzCore, Interval.mem]
  omega

theorem FuzzyVal.defuzzCore_mem_support (q : FuzzyVal) (hwf : q.wfB = true) :
    q.supportInterval.mem q.defuzzCore := by
  have hcore := q.defuzzCore_mem_core hwf
  rw [← q.alphaCut_thousand] at hcore
  have h0 := alphaCut_antitone q hwf (a1 := 0) (a2 := 1000) (by decide) q.defuzzCore hcore
  rwa [q.alphaCut_zero] at h0

/-- Contextual fuzzy meet (`q1 ⊓ q2`): refines a lexical modifier (e.g. `~brieflyDry`) with an
    explicit parenthetical hint (e.g. `(10-15 min)`), returning `none` if disjoint. -/
def FuzzyVal.meet (q1 q2 : FuzzyVal) : Option FuzzyVal :=
  match Interval.intersect q1.supportInterval q2.supportInterval with
  | none => none
  | some supp =>
    match Interval.intersect q1.coreInterval q2.coreInterval with
    | some core =>
      some { suppLo := supp.lo, coreLo := max supp.lo core.lo,
             coreHi := min supp.hi core.hi, suppHi := supp.hi,
             label := q1.label ++ "⊓" ++ q2.label }
    | none =>
      some { suppLo := supp.lo, coreLo := supp.lo,
             coreHi := supp.hi, suppHi := supp.hi,
             label := q1.label ++ "⊓" ++ q2.label }

theorem FuzzyVal.meet_none_implies_contradiction {q1 q2 : FuzzyVal}
    (hnone : FuzzyVal.meet q1 q2 = none) :
    ∀ x : Int, ¬(q1.supportInterval.mem x ∧ q2.supportInterval.mem x) := by
  unfold FuzzyVal.meet at hnone
  cases hs : Interval.intersect q1.supportInterval q2.supportInterval with
  | none => exact Interval.intersect_none_disjoint hs
  | some supp =>
    rw [hs] at hnone
    cases hc : Interval.intersect q1.coreInterval q2.coreInterval <;>
      simp [hc] at hnone

def clampFuzzyToCore (q : FuzzyVal) : FuzzyVal :=
  { suppLo := q.coreLo, coreLo := q.coreLo, coreHi := q.coreHi, suppHi := q.coreHi,
    label := q.label ++ "[narrowed->core]" }

/-! ### Grounded wet-lab (WLP) and chemical synthesis (Chemputer XDL) fuzzy temporal lexicon -/
namespace FuzzyLexicon

def roomTemp : FuzzyVal :=
  { suppLo := 180, coreLo := 210, coreHi := 240, suppHi := 270, label := "~RT" }

def coldRoom : FuzzyVal :=
  { suppLo := 20, coreLo := 35, coreHi := 50, suppHi := 80, label := "~cold_room" }

def onIce : FuzzyVal :=
  { suppLo := 0, coreLo := 0, coreHi := 20, suppHi := 40, label := "~on_ice" }

def bodyTemp37C : FuzzyVal :=
  { suppLo := 365, coreLo := 368, coreHi := 372, suppHi := 375, label := "~37C" }

def overnight : FuzzyVal :=
  { suppLo := 28800, coreLo := 43200, coreHi := 50400, suppHi := 64800, label := "~overnight(8-18h)" }

def brieflyWash : FuzzyVal :=
  { suppLo := 10, coreLo := 20, coreHi := 45, suppHi := 90, label := "~briefly_wash" }

def brieflyDry : FuzzyVal :=
  { suppLo := 180, coreLo := 600, coreHi := 900, suppHi := 1200, label := "~briefly_dry" }

def immediatelyLag : FuzzyVal :=
  { suppLo := 0, coreLo := 0, coreHi := 5, suppHi := 15, label := "~immediately" }

def quicklyLag : FuzzyVal :=
  { suppLo := 0, coreLo := 5, coreHi := 15, suppHi := 30, label := "~quickly" }

def gentlyMix : FuzzyVal :=
  { suppLo := 40, coreLo := 80, coreHi := 160, suppHi := 240, label := "~gently" }

def wellMix : FuzzyVal :=
  { suppLo := 180, coreLo := 300, coreHi := 500, suppHi := 750, label := "~mix_well" }

def vigorouslyVortex : FuzzyVal :=
  { suppLo := 800, coreLo := 1200, coreHi := 1800, suppHi := 2500, label := "~vigorously" }

def xdlStir24h : FuzzyVal :=
  { suppLo := 82800, coreLo := 86400, coreHi := 86400, suppHi := 93600, label := "~xdl_stir_24h[23..26h]" }

def xdlStir12h : FuzzyVal :=
  { suppLo := 41400, coreLo := 43200, coreHi := 43200, suppHi := 46800, label := "~xdl_stir_12h[11.5..13h]" }

def xdlEvap15m : FuzzyVal :=
  { suppLo := 780, coreLo := 900, coreHi := 900, suppHi := 1200, label := "~xdl_evap_15m[13..20m]" }

end FuzzyLexicon

/-- Scheduled workcell operation carrying a trapezoidal chemical-validity duration envelope `durS`,
    chosen execution duration `scheduledDurS`, optional instrument runtime jitter `execJitterS`,
    and optional phenomenological sensor requirement `requiredSensor`. -/
structure FuzzySchedOp where
  opId           : Nat
  name           : String := "op"
  poolId         : Nat
  machineIdx     : Nat
  poolCap        : Nat
  startS         : Int
  scheduledDurS  : Int
  durS           : FuzzyVal
  execJitterS    : FuzzyVal := FuzzyVal.crisp 0
  releaseS       : Int := 0
  deadlineS      : Int
  requiredSensor : Option String := none
  deriving DecidableEq, Repr

def FuzzySchedOp.scheduledEndS (o : FuzzySchedOp) : Int :=
  o.startS + o.scheduledDurS

def FuzzySchedOp.endAtAlpha (alphaPermille : Nat) (o : FuzzySchedOp) : Int :=
  o.startS + o.scheduledDurS + max 0 (o.execJitterS.alphaCut alphaPermille).hi

/-- Precedence and difference-bound lag edge `predOpId -> succOpId` in `FuzzyDBM`. -/
structure FuzzyPrecedenceEdge where
  predOpId      : Nat
  succOpId      : Nat
  lagS          : FuzzyVal := FuzzyVal.crisp 0
  maxQuenchLagS : Option Int := none
  hazard        : String := "CAUSAL"
  deriving DecidableEq, Repr

/-- Workcell sensor and human-watchpoint capabilities for modal `observe_until` steps. -/
structure FuzzyWorkcellCaps where
  availableSensors : List String := []
  humanWatchpoint  : Bool := false
  deriving DecidableEq, Repr

/-- Self-contained fuzzy workcell protocol + schedule witness bundle. -/
structure FuzzyWorkcellProtocol where
  name  : String
  ops   : List FuzzySchedOp
  edges : List FuzzyPrecedenceEdge
  deriving DecidableEq, Repr

def hasUniqueFuzzyOpIds : List FuzzySchedOp → Bool
  | [] => true
  | o :: rest => rest.all (fun x => decide (o.opId ≠ x.opId)) && hasUniqueFuzzyOpIds rest

def lookupFuzzyOp (ops : List FuzzySchedOp) (oid : Nat) : Option FuzzySchedOp :=
  ops.find? (fun o => o.opId == oid)

def fuzzyOpBoundsAtAlpha (alphaPermille : Nat) (o : FuzzySchedOp) : Bool :=
  o.durS.wfB &&
  o.execJitterS.wfB &&
  decide (0 < o.scheduledDurS ∧
          o.durS.suppLo ≤ o.scheduledDurS ∧
          o.scheduledDurS ≤ o.durS.suppHi ∧
          o.machineIdx < o.poolCap ∧
          0 ≤ o.releaseS ∧
          o.releaseS ≤ o.startS ∧
          o.endAtAlpha alphaPermille ≤ o.deadlineS)

def fuzzyEdgeOKAtAlpha (alphaPermille : Nat) (ops : List FuzzySchedOp)
    (e : FuzzyPrecedenceEdge) : Bool :=
  match lookupFuzzyOp ops e.predOpId, lookupFuzzyOp ops e.succOpId with
  | some pred, some succ =>
    e.lagS.wfB &&
    decide (e.predOpId ≠ e.succOpId ∧
            pred.endAtAlpha alphaPermille ≤ succ.startS ∧
            pred.scheduledEndS + e.lagS.suppLo ≤ succ.startS) &&
    (match e.maxQuenchLagS with
     | none => true
     | some maxLag =>
       decide (succ.startS - pred.scheduledEndS ≤ maxLag ∧
               (e.lagS.alphaCut alphaPermille).hi ≤ maxLag))
  | _, _ => false

def fuzzyPairDisjointAtAlpha (alphaPermille : Nat) (a b : FuzzySchedOp) : Bool :=
  decide (a.opId = b.opId ∨
          a.poolId ≠ b.poolId ∨
          a.machineIdx ≠ b.machineIdx ∨
          a.endAtAlpha alphaPermille ≤ b.startS ∨
          b.endAtAlpha alphaPermille ≤ a.startS)

def allFuzzyPairsDisjointAtAlpha (alphaPermille : Nat) (ops : List FuzzySchedOp) : Bool :=
  ops.all (fun a => ops.all (fun b => fuzzyPairDisjointAtAlpha alphaPermille a b))

/-- Executable `FuzzyDBM` schedule verifier at confidence level `alphaPermille ∈ [0, 1000]`. -/
def checkFuzzyScheduleAtAlpha (alphaPermille : Nat) (ops : List FuzzySchedOp)
    (edges : List FuzzyPrecedenceEdge) : Option RegimeViolation :=
  firstViolation
    [ (hasUniqueFuzzyOpIds ops,
        { rule := "fuzzy_duplicate_op_id",
          detail := "every FuzzySchedOp must carry a distinct opId" }),
      (ops.all (fuzzyOpBoundsAtAlpha alphaPermille),
        { rule := "fuzzy_op_envelope_or_deadline",
          detail := "operation violates trapezoid well-formedness, 0-cut chemical validity support, capacity, release, or deadline" }),
      (edges.all (fuzzyEdgeOKAtAlpha alphaPermille ops),
        { rule := "fuzzy_dbm_precedence_or_quench",
          detail := "precedence edge violates causal completion, minimum lag, or quench deadline at alpha-cut" }),
      (allFuzzyPairsDisjointAtAlpha alphaPermille ops,
        { rule := "fuzzy_machine_mutual_exclusion",
          detail := "two operations overlap on the same workcell instrument lane under alpha-cut jitter" }) ]

/-- Per-operation temporal holding slack `suppHi - suppLo` preserved over crisp compilation. -/
def opFuzzySlackS (o : FuzzySchedOp) : Int :=
  o.durS.suppHi - o.durS.suppLo

/-- Total preserved temporal flexibility (in seconds) across all operations in a fuzzy schedule. -/
def preservedFuzzySlackS : List FuzzySchedOp → Int
  | [] => 0
  | o :: rest => opFuzzySlackS o + preservedFuzzySlackS rest

def narrowFuzzyOpToCore (o : FuzzySchedOp) : FuzzySchedOp :=
  { o with
    scheduledDurS := max o.durS.coreLo (min o.durS.coreHi o.scheduledDurS)
    durS := clampFuzzyToCore o.durS
    execJitterS := clampFuzzyToCore o.execJitterS }

def narrowFuzzyEdgeToCore (e : FuzzyPrecedenceEdge) : FuzzyPrecedenceEdge :=
  { e with lagS := clampFuzzyToCore e.lagS }

def findMissingSensorOnFuzzyOp (caps : FuzzyWorkcellCaps) (o : FuzzySchedOp) : Option String :=
  match o.requiredSensor with
  | none => none
  | some sid =>
    if !(caps.availableSensors.any (· == sid)) && !caps.humanWatchpoint then
      some s!"operation '{o.name}' requires live sensor '{sid}' or humanWatchpoint"
    else
      none

def findMissingWorkcellSensor (caps : FuzzyWorkcellCaps) (ops : List FuzzySchedOp) : Option String :=
  ops.findSome? (findMissingSensorOnFuzzyOp caps)

/-- Four-valued Possibilistic (`Π / N`) L5 workcell schedule verification verdict. -/
inductive FuzzyScheduleVerdict where
  | necessarilyFeasible (ops : List FuzzySchedOp) (preservedSlackS : Int)
  | coreFeasibleNeedsNarrowing (tailViolation : RegimeViolation)
      (narrowedOps : List FuzzySchedOp) (narrowedEdges : List FuzzyPrecedenceEdge)
  | epistemicSensorRequired (detail : String)
  | infeasible (violation : RegimeViolation)
  deriving DecidableEq, Repr

/-- Verify a fuzzy workcell schedule across `0`-cut necessity (`α = 0‰`), `1`-cut possibility
    narrowing (`α = 1000‰`), and epistemic sensor obligations. -/
def verifyFuzzyWorkcellSchedule (caps : FuzzyWorkcellCaps)
    (ops : List FuzzySchedOp) (edges : List FuzzyPrecedenceEdge) : FuzzyScheduleVerdict :=
  match findMissingWorkcellSensor caps ops with
  | some msg => .epistemicSensorRequired msg
  | none =>
    match checkFuzzyScheduleAtAlpha 0 ops edges with
    | none => .necessarilyFeasible ops (preservedFuzzySlackS ops)
    | some suppViol =>
      let narOps := ops.map narrowFuzzyOpToCore
      let narEdges := edges.map narrowFuzzyEdgeToCore
      match checkFuzzyScheduleAtAlpha 0 narOps narEdges with
      | none => .coreFeasibleNeedsNarrowing suppViol narOps narEdges
      | some coreViol => .infeasible coreViol

/-! ### Machine-Checked `FuzzyDBM` Soundness Meta-Theorems -/

/-- Predicate asserting every operation's scheduled duration target lies inside its `1`-cut core. -/
def isCoreTargetedSchedule (ops : List FuzzySchedOp) : Prop :=
  ∀ o ∈ ops, o.durS.wfB = true ∧ (o.durS.alphaCut 1000).mem o.scheduledDurS

/-- Predicate asserting every operation's scheduled duration lies inside its `0`-cut chemical
    validity support envelope `[suppLo, suppHi]`. -/
def isWithinChemicalSupportEnvelope (ops : List FuzzySchedOp) : Prop :=
  ∀ o ∈ ops, (o.durS.alphaCut 0).mem o.scheduledDurS ∧ o.durS.supportInterval.mem o.scheduledDurS

/-- Core-Target Inclusion Soundness (`core_schedule_valid_in_support`):
    Every schedule targeting `1`-cut core durations (`α = 1000‰`, including `defuzzCore` makespan
    targets) provably lies inside the `0`-cut chemical validity support envelope (`α = 0‰`),
    while leaving the surrounding `[suppLo, suppHi]` slack available for contention resolution. -/
theorem core_schedule_valid_in_support (ops : List FuzzySchedOp)
    (hcore : isCoreTargetedSchedule ops) :
    isWithinChemicalSupportEnvelope ops := by
  intro o ho
  rcases hcore o ho with ⟨hwf, hmem1000⟩
  have hmem0 : (o.durS.alphaCut 0).mem o.scheduledDurS :=
    alphaCut_antitone o.durS hwf (a1 := 0) (a2 := 1000) (by decide) o.scheduledDurS hmem1000
  have hsupp : o.durS.supportInterval.mem o.scheduledDurS := by
    rwa [o.durS.alphaCut_zero] at hmem0
  exact ⟨hmem0, hsupp⟩

/-- Monotonicity of `checkFuzzyScheduleAtAlpha`: if a fuzzy schedule passes full `0`-cut support
    verification (`α = 0‰`), it is guaranteed feasible at every higher confidence cut `α`
    (including the `1`-cut core `α = 1000‰`). -/
theorem support_feasible_implies_alpha_feasible (alphaPermille : Nat)
    (ops : List FuzzySchedOp) (edges : List FuzzyPrecedenceEdge)
    (hok : checkFuzzyScheduleAtAlpha 0 ops edges = none) :
    checkFuzzyScheduleAtAlpha alphaPermille ops edges = none := by
  unfold checkFuzzyScheduleAtAlpha at hok ⊢
  simp only [firstViolation_cons, firstViolation_nil, and_true, List.all_eq_true] at hok ⊢
  rcases hok with ⟨huniq, hops0, hedges0, hdis0⟩
  have hend_le : ∀ x ∈ ops, x.endAtAlpha alphaPermille ≤ x.endAtAlpha 0 := by
    intro x hx
    have hbx := hops0 x hx
    unfold fuzzyOpBoundsAtAlpha at hbx
    simp only [Bool.and_eq_true] at hbx
    have hjwf : x.execJitterS.wfB = true := hbx.1.2
    have hhi := alphaCut_hi_antitone x.execJitterS hjwf (a1 := 0) (a2 := alphaPermille) (Nat.zero_le _)
    unfold FuzzySchedOp.endAtAlpha
    omega
  refine ⟨huniq, ?_, ?_, ?_⟩
  · intro o ho
    have hb0 := hops0 o ho
    have hle := hend_le o ho
    unfold fuzzyOpBoundsAtAlpha at hb0 ⊢
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hb0 ⊢
    rcases hb0 with ⟨⟨hdwf, hjwf⟩, hpos, hlo, hhi, hcap, hrel0, hrel, hdl⟩
    exact ⟨⟨hdwf, hjwf⟩, hpos, hlo, hhi, hcap, hrel0, hrel, by omega⟩
  · intro e he
    have he0 := hedges0 e he
    unfold fuzzyEdgeOKAtAlpha at he0 ⊢
    cases hp : lookupFuzzyOp ops e.predOpId with
    | none => simp [hp] at he0
    | some pred =>
      cases hs : lookupFuzzyOp ops e.succOpId with
      | none => simp [hp, hs] at he0
      | some succ =>
        simp only [hp, hs] at he0 ⊢
        have hpred_mem : pred ∈ ops := List.mem_of_find?_eq_some hp
        have hpred_le := hend_le pred hpred_mem
        simp only [Bool.and_eq_true, decide_eq_true_eq] at he0 ⊢
        rcases he0 with ⟨⟨hlwf, hne, hpend, hminlag⟩, hquench⟩
        have hlag_hi := alphaCut_hi_antitone e.lagS hlwf (a1 := 0) (a2 := alphaPermille) (Nat.zero_le _)
        refine ⟨⟨hlwf, hne, by omega, hminlag⟩, ?_⟩
        cases hq : e.maxQuenchLagS with
        | none => simp
        | some maxLag =>
          rw [hq] at hquench
          simp only [decide_eq_true_eq] at hquench ⊢
          omega
  · unfold allFuzzyPairsDisjointAtAlpha at hdis0 ⊢
    rw [List.all_eq_true] at hdis0 ⊢
    intro a ha
    rw [List.all_eq_true]
    intro b hb
    have ha0 := hdis0 a ha
    rw [List.all_eq_true] at ha0
    have hab0 := ha0 b hb
    have hla := hend_le a ha
    have hlb := hend_le b hb
    unfold fuzzyPairDisjointAtAlpha at hab0 ⊢
    apply decide_eq_true
    rcases of_decide_eq_true hab0 with hid | hp | hm | h1 | h2
    · exact Or.inl hid
    · exact Or.inr (Or.inl hp)
    · exact Or.inr (Or.inr (Or.inl hm))
    · exact Or.inr (Or.inr (Or.inr (Or.inl (by omega))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (by omega))))

/-- Fuzzy Quench Deadline Soundness (`fuzzy_quench_deadline_sound`):
    Whenever `checkFuzzyScheduleAtAlpha alphaPermille ops edges = none`, for every precedence edge
    `e ∈ edges` carrying a hard chemical quench deadline `e.maxQuenchLagS = some maxLag` and ANY
    concrete handoff lag realization `actualLag ∈ [e.lagS]_α`, `actualLag ≤ maxLag` AND the
    scheduled handoff gap `succ.startS - pred.scheduledEndS` satisfies `0 ≤ gap ≤ maxLag`
    (when `0 ≤ e.lagS.suppLo`). -/
theorem fuzzy_quench_deadline_sound (alphaPermille : Nat)
    (ops : List FuzzySchedOp) (edges : List FuzzyPrecedenceEdge)
    (e : FuzzyPrecedenceEdge) (maxLag actualLag : Int)
    (hok : checkFuzzyScheduleAtAlpha alphaPermille ops edges = none)
    (he : e ∈ edges)
    (hq : e.maxQuenchLagS = some maxLag)
    (hreal : (e.lagS.alphaCut alphaPermille).mem actualLag) :
    actualLag ≤ maxLag ∧
    ∃ pred succ,
      lookupFuzzyOp ops e.predOpId = some pred ∧
      lookupFuzzyOp ops e.succOpId = some succ ∧
      pred.endAtAlpha alphaPermille ≤ succ.startS ∧
      succ.startS - pred.scheduledEndS ≤ maxLag := by
  unfold checkFuzzyScheduleAtAlpha at hok
  simp only [firstViolation_cons, firstViolation_nil, and_true, List.all_eq_true] at hok
  rcases hok with ⟨_, _, hedges, _⟩
  have heok := hedges e he
  unfold fuzzyEdgeOKAtAlpha at heok
  cases hp : lookupFuzzyOp ops e.predOpId with
  | none => simp [hp] at heok
  | some pred =>
    cases hs : lookupFuzzyOp ops e.succOpId with
    | none => simp [hp, hs] at heok
    | some succ =>
      simp only [hp, hs, hq, Bool.and_eq_true, decide_eq_true_eq] at heok
      rcases heok with ⟨⟨_, _, hpend, _⟩, hgap, hhi⟩
      simp only [Interval.mem] at hreal
      refine ⟨by omega, pred, succ, rfl, rfl, hpend, hgap⟩

/-- Non-Negativity of Preserved Fuzzy Slack (`preserved_slack_nonneg`):
    For every list of well-formed fuzzy workcell operations (`∀ o ∈ ops, o.durS.wfB = true`),
    total preserved temporal slack `preservedFuzzySlackS ops` is non-negative (`≥ 0`). -/
theorem preserved_slack_nonneg (ops : List FuzzySchedOp)
    (hwf : ∀ o ∈ ops, o.durS.wfB = true) :
    0 ≤ preservedFuzzySlackS ops := by
  induction ops with
  | nil => simp [preservedFuzzySlackS]
  | cons o rest ih =>
    have ho : o.durS.wfB = true := hwf o (List.Mem.head _)
    simp only [FuzzyVal.wfB, decide_eq_true_eq] at ho
    have hrest : 0 ≤ preservedFuzzySlackS rest :=
      ih (fun x hx => hwf x (List.Mem.tail _ hx))
    simp only [preservedFuzzySlackS, opFuzzySlackS]
    omega

/-- Strict Slack Gain Theorem: if at least one well-formed operation in `ops` has a non-degenerate
    fuzzy duration window (`o.durS.suppLo < o.durS.suppHi`), `preservedFuzzySlackS ops > 0`
    (strictly exceeding crisp point compilation's zero slack). -/
theorem preserved_slack_pos_of_wide_op (ops : List FuzzySchedOp) (w : FuzzySchedOp)
    (hwf : ∀ o ∈ ops, o.durS.wfB = true)
    (hmem : w ∈ ops)
    (hwide : w.durS.suppLo < w.durS.suppHi) :
    0 < preservedFuzzySlackS ops := by
  induction ops with
  | nil => cases hmem
  | cons o rest ih =>
    simp only [preservedFuzzySlackS, opFuzzySlackS]
    cases hmem with
    | head _ =>
      have hrest := preserved_slack_nonneg rest (fun x hx => hwf x (List.Mem.tail _ hx))
      omega
    | tail _ htl =>
      have ho : o.durS.wfB = true := hwf o (List.Mem.head _)
      simp only [FuzzyVal.wfB, decide_eq_true_eq] at ho
      have hpos := ih (fun x hx => hwf x (List.Mem.tail _ hx)) htl
      omega

/-- Auto-Narrowing Soundness: whenever `verifyFuzzyWorkcellSchedule` returns
    `.coreFeasibleNeedsNarrowing`, the returned narrowed schedule provably passes full `0`-cut
    `FuzzyDBM` verification (`checkFuzzyScheduleAtAlpha 0 narOps narEdges = none`). -/
theorem coreFeasibleNarrowing_implies_narrowed_verified
    (caps : FuzzyWorkcellCaps) (ops narOps : List FuzzySchedOp)
    (edges narEdges : List FuzzyPrecedenceEdge) (viol : RegimeViolation)
    (hver : verifyFuzzyWorkcellSchedule caps ops edges =
            .coreFeasibleNeedsNarrowing viol narOps narEdges) :
    checkFuzzyScheduleAtAlpha 0 narOps narEdges = none := by
  unfold verifyFuzzyWorkcellSchedule at hver
  cases hsens : findMissingWorkcellSensor caps ops with
  | some msg => rw [hsens] at hver; contradiction
  | none =>
    rw [hsens] at hver
    cases h0 : checkFuzzyScheduleAtAlpha 0 ops edges with
    | none => rw [h0] at hver; contradiction
    | some sv =>
      rw [h0] at hver
      dsimp only at hver
      cases hnar : checkFuzzyScheduleAtAlpha 0 (ops.map narrowFuzzyOpToCore) (edges.map narrowFuzzyEdgeToCore) with
      | none =>
        rw [hnar] at hver
        injection hver with _ h1 h2
        rw [← h1, ← h2]
        exact hnar
      | some cv =>
        rw [hnar] at hver; contradiction

/-- Epistemic Sensor Firewall Theorem: any workcell schedule containing an undischarged
    phenomenological sensor requirement never compiles to `.necessarilyFeasible` or
    `.coreFeasibleNeedsNarrowing`. -/
theorem undischarged_sensor_blocks_fuzzy_schedule
    (caps : FuzzyWorkcellCaps) (ops : List FuzzySchedOp) (edges : List FuzzyPrecedenceEdge)
    (o : FuzzySchedOp) (sid : String)
    (hmem : o ∈ ops)
    (hreq : o.requiredSensor = some sid)
    (hnoSens : caps.availableSensors.any (· == sid) = false)
    (hnoHum : caps.humanWatchpoint = false) :
    ∃ msg, verifyFuzzyWorkcellSchedule caps ops edges = .epistemicSensorRequired msg := by
  unfold verifyFuzzyWorkcellSchedule
  suffices hfind : ∃ msg, findMissingWorkcellSensor caps ops = some msg by
    rcases hfind with ⟨msg, hm⟩
    rw [hm]
    exact ⟨msg, rfl⟩
  unfold findMissingWorkcellSensor
  induction ops with
  | nil => cases hmem
  | cons hd tl ih =>
    simp only [List.findSome?_cons]
    cases hhd : findMissingSensorOnFuzzyOp caps hd with
    | some v => exact ⟨v, rfl⟩
    | none =>
      cases hmem with
      | head _ =>
        simp [findMissingSensorOnFuzzyOp, hreq, hnoSens, hnoHum] at hhd
      | tail _ htl => exact ih htl

/-! ### Native Lean 4 Embedded Workcell Protocol & Schedule DSL (`fqty%`, `fop%`, `fedge%`) -/

declare_syntax_cat l5_fuzzy_qty
syntax "crisp(" term ")"                                       : l5_fuzzy_qty
syntax "tol(" term:max "+-" term:max ")"                       : l5_fuzzy_qty
syntax "trap(" term "," term "," term "," term ";" str ")"     : l5_fuzzy_qty
syntax "~" ident                                               : l5_fuzzy_qty

syntax "fqty%" l5_fuzzy_qty : term

macro_rules
  | `(fqty% crisp($e))      => `(FuzzyVal.crisp $e)
  | `(fqty% tol($v +- $t))  => `(FuzzyVal.withTol $v $t)
  | `(fqty% trap($a, $b, $c, $d; $lbl)) =>
      `({ suppLo := $a, coreLo := $b, coreHi := $c, suppHi := $d, label := $lbl : FuzzyVal })
  | `(fqty% ~roomTemp)      => `(FuzzyLexicon.roomTemp)
  | `(fqty% ~coldRoom)      => `(FuzzyLexicon.coldRoom)
  | `(fqty% ~onIce)         => `(FuzzyLexicon.onIce)
  | `(fqty% ~body37C)       => `(FuzzyLexicon.bodyTemp37C)
  | `(fqty% ~overnight)     => `(FuzzyLexicon.overnight)
  | `(fqty% ~brieflyWash)   => `(FuzzyLexicon.brieflyWash)
  | `(fqty% ~brieflyDry)    => `(FuzzyLexicon.brieflyDry)
  | `(fqty% ~immediately)   => `(FuzzyLexicon.immediatelyLag)
  | `(fqty% ~quickly)       => `(FuzzyLexicon.quicklyLag)
  | `(fqty% ~gently)        => `(FuzzyLexicon.gentlyMix)
  | `(fqty% ~mixWell)       => `(FuzzyLexicon.wellMix)
  | `(fqty% ~vigorously)    => `(FuzzyLexicon.vigorouslyVortex)
  | `(fqty% ~xdlStir24h)    => `(FuzzyLexicon.xdlStir24h)
  | `(fqty% ~xdlStir12h)    => `(FuzzyLexicon.xdlStir12h)
  | `(fqty% ~xdlEvap15m)    => `(FuzzyLexicon.xdlEvap15m)

declare_syntax_cat l5_fuzzy_op
syntax "sched_op" term:max str "pool" term:max "lane" term:max "cap" term:max
       "start" term:max "exec" term:max "dur" l5_fuzzy_qty "deadline" term:max : l5_fuzzy_op
syntax "sensor_op" term:max str "pool" term:max "lane" term:max "cap" term:max
       "start" term:max "exec" term:max "dur" l5_fuzzy_qty "deadline" term:max "sensor" str : l5_fuzzy_op
syntax "jitter_op" term:max str "pool" term:max "lane" term:max "cap" term:max
       "start" term:max "exec" term:max "dur" l5_fuzzy_qty "jitter" l5_fuzzy_qty "deadline" term:max : l5_fuzzy_op

syntax "fop%" l5_fuzzy_op : term

macro_rules
  | `(fop% sched_op $id $nm pool $p lane $m cap $c start $st exec $ex dur $d:l5_fuzzy_qty deadline $dl) =>
      `({ opId := $id, name := $nm, poolId := $p, machineIdx := $m, poolCap := $c,
          startS := $st, scheduledDurS := $ex, durS := (fqty% $d),
          deadlineS := $dl : FuzzySchedOp })
  | `(fop% sensor_op $id $nm pool $p lane $m cap $c start $st exec $ex dur $d:l5_fuzzy_qty deadline $dl sensor $sid) =>
      `({ opId := $id, name := $nm, poolId := $p, machineIdx := $m, poolCap := $c,
          startS := $st, scheduledDurS := $ex, durS := (fqty% $d),
          deadlineS := $dl, requiredSensor := some $sid : FuzzySchedOp })
  | `(fop% jitter_op $id $nm pool $p lane $m cap $c start $st exec $ex dur $d:l5_fuzzy_qty jitter $j:l5_fuzzy_qty deadline $dl) =>
      `({ opId := $id, name := $nm, poolId := $p, machineIdx := $m, poolCap := $c,
          startS := $st, scheduledDurS := $ex, durS := (fqty% $d), execJitterS := (fqty% $j),
          deadlineS := $dl : FuzzySchedOp })

declare_syntax_cat l5_fuzzy_edge
syntax "fedge" term:max "->" term:max "lag" l5_fuzzy_qty : l5_fuzzy_edge
syntax "quench_fedge" term:max "->" term:max "lag" l5_fuzzy_qty "deadline" term:max : l5_fuzzy_edge

syntax "fedge%" l5_fuzzy_edge : term

macro_rules
  | `(fedge% fedge $u -> $v lag $l:l5_fuzzy_qty) =>
      `({ predOpId := $u, succOpId := $v, lagS := (fqty% $l) : FuzzyPrecedenceEdge })
  | `(fedge% quench_fedge $u -> $v lag $l:l5_fuzzy_qty deadline $dl) =>
      `({ predOpId := $u, succOpId := $v, lagS := (fqty% $l),
          maxQuenchLagS := some $dl, hazard := "QUENCH" : FuzzyPrecedenceEdge })

macro "fuzzy_workcell_protocol " nm:str " ops " "[" os:l5_fuzzy_op,* "]" " edges " "[" es:l5_fuzzy_edge,* "]" : term =>
  `({ name := $nm, ops := [ $[fop% $os],* ], edges := [ $[fedge% $es],* ] : FuzzyWorkcellProtocol })

/-! ### Compile-Time `#guard` Corpus Witnesses: WLP-106 Silver Stain (`57,534 s` Slack) & Chemputer `XDL_1_4a` -/

/-- Witness 1: Real WLP `protocol_106` (Pierce Silver Stain Kit) on a 3-pool workcell
    (`pool 0` = liquid handler, `pool 1` = orbital gel shaker, `pool 2` = RGB imaging hood).
    Preserves `4 + 57,300 + 150 + 80 = 57,534 s` (~16 h) of chemical-validity slack while enforcing
    `≤ 20 s` developer quench lag, `≤ 15 s` acetic-acid stop lag, and live camera watchpoint. -/
def wlp106SilverStainSchedule : FuzzyWorkcellProtocol :=
  fuzzy_workcell_protocol "WLP_106_Pierce_Silver_Stain"
    ops [
      sched_op 0 "xfer_sensitizer" pool 0 lane 0 cap 1 start 0 exec 15 dur crisp(15) deadline 65000,
      sched_op 1 "incubate_sensitizer_1min" pool 1 lane 0 cap 2 start 15 exec 60
        dur trap(58, 60, 60, 62; "exactly_1min") deadline 65000,
      sched_op 2 "incubate_stain_30min_to_overnight" pool 1 lane 0 cap 2 start 75 exec 1800
        dur trap(300, 1800, 1800, 57600; "30min[5m..overnight]") deadline 65000,
      sched_op 3 "xfer_quench_developer" pool 0 lane 0 cap 1 start 1880 exec 15 dur crisp(15) deadline 65000,
      sensor_op 4 "observe_protein_bands" pool 2 lane 0 cap 1 start 1895 exec 150
        dur trap(30, 120, 180, 180; "bands_2_to_3_min") deadline 65000 sensor "gel_tray_camera_rgb",
      sched_op 5 "xfer_quench_stop_acoh" pool 0 lane 0 cap 1 start 2050 exec 15 dur crisp(15) deadline 65000,
      sched_op 6 "briefly_wash_gel" pool 1 lane 0 cap 2 start 2065 exec 32 dur ~brieflyWash deadline 65000
    ]
    edges [
      fedge 0 -> 1 lag crisp(0),
      fedge 1 -> 2 lag crisp(0),
      quench_fedge 2 -> 3 lag ~immediately deadline 20,
      fedge 3 -> 4 lag crisp(0),
      quench_fedge 4 -> 5 lag ~immediately deadline 15,
      fedge 5 -> 6 lag crisp(0)
    ]

-- 1a. Blind workcell lacking RGB camera or human watchpoint is blocked by epistemic sensor firewall!
#guard (match verifyFuzzyWorkcellSchedule {} wlp106SilverStainSchedule.ops wlp106SilverStainSchedule.edges with
        | .epistemicSensorRequired _ => true
        | _ => false) == true

-- 1b. Camera-equipped workcell compiles to `.necessarilyFeasible` with exact `57,534 s` preserved slack!
#guard (match verifyFuzzyWorkcellSchedule { availableSensors := ["gel_tray_camera_rgb"] }
                wlp106SilverStainSchedule.ops wlp106SilverStainSchedule.edges with
        | .necessarilyFeasible checkedOps slack => checkedOps.length == 7 && slack == 57534
        | _ => false) == true

/-- Witness 1c (Contention Resolution): A background liquid-handling batch occupies `pool 0`
    over `[1860, 4200)`. Crisp compilation (`dur = crisp(1800)`) deadlocks on the `20 s` quench
    window, whereas `FuzzyDBM` stretches `op 2` to `4130 s ∈ [300, 57600]` so `op 3` starts at
    `4210 s` (`5 s` lag `≤ 20 s`) with zero violations! -/
def wlp106ContendedResolvedSchedule : FuzzyWorkcellProtocol :=
  fuzzy_workcell_protocol "WLP_106_Contended_LiquidHandler_Resolved"
    ops [
      sched_op 100 "bg_plate_fill_batch" pool 0 lane 0 cap 1 start 1860 exec 2340 dur crisp(2340) deadline 65000,
      sched_op 0 "xfer_sensitizer" pool 0 lane 0 cap 1 start 0 exec 15 dur crisp(15) deadline 65000,
      sched_op 1 "incubate_sensitizer_1min" pool 1 lane 0 cap 2 start 15 exec 60
        dur trap(58, 60, 60, 62; "exactly_1min") deadline 65000,
      sched_op 2 "incubate_stain_stretched_for_contention" pool 1 lane 0 cap 2 start 75 exec 4130
        dur trap(300, 1800, 1800, 57600; "30min[5m..overnight]") deadline 65000,
      sched_op 3 "xfer_quench_developer" pool 0 lane 0 cap 1 start 4210 exec 15 dur crisp(15) deadline 65000,
      sensor_op 4 "observe_protein_bands" pool 2 lane 0 cap 1 start 4225 exec 150
        dur trap(30, 120, 180, 180; "bands_2_to_3_min") deadline 65000 sensor "gel_tray_camera_rgb",
      sched_op 5 "xfer_quench_stop_acoh" pool 0 lane 0 cap 1 start 4380 exec 15 dur crisp(15) deadline 65000,
      sched_op 6 "briefly_wash_gel" pool 1 lane 0 cap 2 start 4395 exec 32 dur ~brieflyWash deadline 65000
    ]
    edges [
      fedge 0 -> 1 lag crisp(0),
      fedge 1 -> 2 lag crisp(0),
      quench_fedge 2 -> 3 lag ~immediately deadline 20,
      fedge 3 -> 4 lag crisp(0),
      quench_fedge 4 -> 5 lag ~immediately deadline 15,
      fedge 5 -> 6 lag crisp(0)
    ]

#guard (match verifyFuzzyWorkcellSchedule { availableSensors := ["gel_tray_camera_rgb"] }
                wlp106ContendedResolvedSchedule.ops wlp106ContendedResolvedSchedule.edges with
        | .necessarilyFeasible checkedOps slack => checkedOps.length == 8 && slack == 57534
        | _ => false) == true

/-- Witness 2: Chemputer `XDL_1_4a_Synthesis` multi-reactor fork-join workcell schedule
    (`pool 0` = reactor1, `pool 1` = reactor2, `pool 2` = reactor3, `pool 3` = separator,
    `pool 4` = rotavap), executing `queue='A'` reaction holds concurrently with `queue='B'/'C'`
    vessel cleaning cycles! -/
def xdl14aSynthesisSchedule : FuzzyWorkcellProtocol :=
  fuzzy_workcell_protocol "XDL_1_4a_Reductive_Amination_Synthesis"
    ops [
      sched_op 0 "freebase_4_nitrobenzylamine" pool 3 lane 0 cap 1 start 0 exec 600
        dur trap(480, 600, 600, 900; "freebase_add_stir") deadline 180000,
      sched_op 1 "separate_evaporate_workup_1" pool 4 lane 0 cap 1 start 600 exec 900
        dur ~xdlEvap15m deadline 180000,
      sched_op 2 "transfer_rotavap_to_reactor1" pool 0 lane 0 cap 1 start 1500 exec 90
        dur tol(90 +- 10) deadline 180000,
      sched_op 3 "red_amination_stir_24h_queueA" pool 0 lane 0 cap 1 start 1590 exec 86400
        dur ~xdlStir24h deadline 180000,
      sched_op 4 "clean_rotavap_dcm_queueB" pool 4 lane 0 cap 1 start 1590 exec 240
        dur trap(180, 240, 240, 360; "clean_rotavap") deadline 180000,
      sched_op 5 "nabh4_methanol_reduction_reactor2" pool 1 lane 0 cap 1 start 87990 exec 10800
        dur trap(9600, 10800, 10800, 12600; "methanol_add_stir_3h") deadline 180000,
      sched_op 6 "separate_evaporate_workup_2" pool 4 lane 0 cap 1 start 98790 exec 900
        dur ~xdlEvap15m deadline 180000,
      sched_op 7 "zn_nh4cl_nitro_reduction_12h_queueA" pool 2 lane 0 cap 1 start 99690 exec 43200
        dur ~xdlStir12h deadline 180000,
      sched_op 8 "clean_reactor1_dcm_queueC" pool 0 lane 0 cap 1 start 99690 exec 240
        dur trap(180, 240, 240, 360; "clean_reactor1") deadline 180000,
      sched_op 9 "final_separate_evaporate_4a" pool 4 lane 0 cap 1 start 142890 exec 900
        dur ~xdlEvap15m deadline 180000
    ]
    edges [
      fedge 0 -> 1 lag crisp(0),
      fedge 1 -> 2 lag crisp(0),
      fedge 2 -> 3 lag crisp(0),
      fedge 1 -> 4 lag crisp(0),
      fedge 3 -> 5 lag ~quickly,
      fedge 4 -> 6 lag crisp(0),
      fedge 5 -> 6 lag crisp(0),
      fedge 6 -> 7 lag crisp(0),
      fedge 5 -> 8 lag crisp(0),
      fedge 7 -> 9 lag ~quickly
    ]

#guard (match verifyFuzzyWorkcellSchedule {} xdl14aSynthesisSchedule.ops xdl14aSynthesisSchedule.edges with
        | .necessarilyFeasible checkedOps slack => checkedOps.length == 10 && slack == 21260
        | _ => false) == true

/-- Witness 3 (`CORE_FEASIBLE_NEEDS_NARROWING`): Quench step authored with `"Quickly"`
    (`~quickly = ⟨0, 5, 15, 30⟩ s`) against a `20 s` quench deadline fails at `0`-cut (`30 > 20`)
    but succeeds at `1`-cut core (`15 ≤ 20`), triggering automatic core narrowing! -/
def coreNarrowingQuenchSchedule : FuzzyWorkcellProtocol :=
  fuzzy_workcell_protocol "Quickly_Quench_Core_Narrowing_Demo"
    ops [
      sched_op 0 "acid_hydrolysis" pool 1 lane 0 cap 1 start 0 exec 300 dur tol(300 +- 30) deadline 1000,
      sched_op 1 "add_neutralizing_quench" pool 0 lane 0 cap 1 start 310 exec 15 dur crisp(15) deadline 1000
    ]
    edges [
      quench_fedge 0 -> 1 lag ~quickly deadline 20
    ]

#guard (match verifyFuzzyWorkcellSchedule {} coreNarrowingQuenchSchedule.ops coreNarrowingQuenchSchedule.edges with
        | .coreFeasibleNeedsNarrowing viol narOps narEdges =>
            viol.rule == "fuzzy_dbm_precedence_or_quench" &&
            (checkFuzzyScheduleAtAlpha 0 narOps narEdges).isNone
        | _ => false) == true

/-- Witness 4 (`INFEASIBLE`): Scheduled quench start delayed by `45 s > 20 s` deadline fails even
    after `1`-cut core narrowing (`Π = 0`). -/
def infeasibleDelayedQuenchSchedule : FuzzyWorkcellProtocol :=
  fuzzy_workcell_protocol "Delayed_Quench_Infeasible_Demo"
    ops [
      sched_op 0 "acid_hydrolysis" pool 1 lane 0 cap 1 start 0 exec 300 dur crisp(300) deadline 1000,
      sched_op 1 "late_quench" pool 0 lane 0 cap 1 start 345 exec 15 dur crisp(15) deadline 1000
    ]
    edges [
      quench_fedge 0 -> 1 lag ~immediately deadline 20
    ]

#guard (match verifyFuzzyWorkcellSchedule {} infeasibleDelayedQuenchSchedule.ops infeasibleDelayedQuenchSchedule.edges with
        | .infeasible viol => viol.rule == "fuzzy_dbm_precedence_or_quench"
        | _ => false) == true

-- Contextual Fuzzy Meet Witness: WLP-103 `"Dry the pellets briefly (10-15 min)"`
#guard (FuzzyVal.meet FuzzyLexicon.brieflyDry
          { suppLo := 600, coreLo := 600, coreHi := 900, suppHi := 900, label := "(10-15min)" }).isSome == true
#guard (FuzzyVal.meet FuzzyLexicon.brieflyDry
          { suppLo := 86400, coreLo := 86400, coreHi := 86400, suppHi := 86400, label := "(24h)" }).isNone == true

end LabShiftLean
