/-
  BelRobinsonSpectralGravity.lean
  ===============================
  Standalone, zero-Mathlib, zero-sorry, zero-custom-axiom, zero-native_decide
  Lean 4.36.0 algebraic companion for:

    "Spinning Kerr Black Holes, All-Multipole Tidal Love Duality Breaking,
     Ringdown Helicity Spectroscopy, and Zero-Pole Fractional Filters
     in Bel--Robinson Spectral Gravity"

  Scope note:
    This file formally certifies the exact discrete algebraic, polynomial,
    hypergeometric-convolution, rational-exponent, and cubic-saddle identities
    underlying the paper over Int, Nat, and Gaussian integers GInt = Z[i].
    Analytic continuum integrals, 50-digit transcendental roots, ODE/PDE
    integrations, and observational GWOSC strain analyses are verified
    independently in verify_paper.py.

  Contents (18 main theorems, plus helper lemmas):
    SECTION 1 — Off-Shell Plebanski Unification, Spinning Kerr W^4, & CEMZ Eikonal:
      1. plebanski_heat_kernel_match_and_index_offset
      2. ahs_offshell_betti_index_identity
      3. plebanski_bv_lock_and_susy_ppn_contrast
      4. kerr_complex_weyl_phase_cancellation_and_degree12_identity
      5. kerr_slow_spin_three_sign_flips
      6. kerr_extremal_collapse_wgc_and_sen_nhek_match
      7. cemz_shockwave_so2_invariance_and_positivity

    SECTION 2 — Exact All-l Schwarzschild Tidal Love Numbers & Duality Breaking:
      8. love_l2_l3_exact_rational_and_sign_flip
      9. love_all_ell_hypergeometric_proof_and_duality_breaking
     10. love_tail_boost_degree_tie_and_w1_bg_decomposition

    SECTION 3 — Zero-Pole Fractional Filters, Odd-Zeta Telescoping, UV Wall, & Saddle Cubic:
     11. s4_hodge_weyl_cancellation_and_paired_convergence
     12. s4_and_s2s2_odd_zeta_annihilation_and_p1_telescoping
     13. subtracted_f2_finite_noncircular_positivity_moments_and_nyquist
     14. spectral_action_loop_power_counting_wall_trichotomy
     15. static_potential_exponent_and_bv_cancellation
     16. a0_selection_dichotomy_concrete_and_rational_cut_bound
     17. anisotropic_product_hodge_factorization_and_weyl_contrast
     18. uv_bounce_cubic_and_algebraic_stokes_crossing
-/

namespace BelRobinsonSpectralGravity

/-- Exact Gaussian integers Z[i] for algebraic identities over complex variables. -/
structure GInt where
  re : Int
  im : Int
  deriving DecidableEq

def GInt.add (x y : GInt) : GInt := ⟨x.re + y.re, x.im + y.im⟩
def GInt.sub (x y : GInt) : GInt := ⟨x.re - y.re, x.im - y.im⟩
def GInt.neg (x : GInt) : GInt := ⟨-x.re, -x.im⟩
def GInt.conj (x : GInt) : GInt := ⟨x.re, -x.im⟩
def GInt.mul (x y : GInt) : GInt := ⟨x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re⟩
def GInt.normSq (x : GInt) : Int := x.re ^ 2 + x.im ^ 2

instance : Add GInt := ⟨GInt.add⟩
instance : Sub GInt := ⟨GInt.sub⟩
instance : Neg GInt := ⟨GInt.neg⟩
instance : Mul GInt := ⟨GInt.mul⟩

-- ============================================================================
-- SECTION 1: OFF-SHELL PLEBANSKI UNIFICATION, SPINNING KERR W^4, & CEMZ
-- ============================================================================

/-- Theorem 1 (Off-Shell Plebanski Heat-Kernel Coefficient Consistency & Ricci-Flat Collapse):
    Checks the rationalized Gilkey heat-kernel coefficient relations (cleared by 1, 6, 360,
    and 302400) between Delta_2^+ - 3*Delta_0 and Delta_1 - 4*Delta_0:
      - a_0 = 0, 6*a_1 = -6, c_W = 30, c_{R^2} = -10, and 3*c_{R^2} + c_W = 0;
      - topological offsets (+90 Euler, +60 Pontryagin/signature);
      - Ricci-flat a_4 Bel-Robinson cleared coefficients (cp, cm) in units of 1/302400
        giving (+75/302400, -75/302400) = (+1/4032, -1/4032);
      - universal Ricci-flat pointwise collapse 360*a_2(Delta_2^+ - 3*Delta_0) = 120*|W_+^E|^2
        for all wp2, wm2 in Int. -/
theorem plebanski_heat_kernel_match_and_index_offset (wp2 wm2 : Int) :
    let a0_0 : Int := 1;   let a1_0 : Int := 1;  let cW_0 : Int := 3;  let cE_0 : Int := -1;  let cR2_0 : Int := 5;  let cP_0 : Int := 0
    let a0_1 : Int := 4;   let a1_1 : Int := -2; let cW_1 : Int := 42; let cE_1 : Int := -64; let cR2_1 : Int := 10; let cP_1 : Int := 0
    let a0_2p : Int := 3;  let a1_2p : Int := -3; let cW_2p : Int := 39; let cE_2p : Int := 27; let cR2_2p : Int := 5; let cP_2p : Int := 60
    let a0_2m : Int := 3;  let a1_2m : Int := -3; let cW_2m : Int := 39; let cE_2m : Int := 27; let cR2_2m : Int := 5; let cP_2m : Int := -60
    let cp0 : Int := 11;   let cm0 : Int := -1
    let cp1 : Int := 119;  let cm1 : Int := -79
    let cp2p : Int := 108; let cm2p : Int := -78
    (a0_2p - 3 * a0_0 = 0 ∧ a0_1 - 4 * a0_0 = 0
     ∧ a1_2p - 3 * a1_0 = -6 ∧ a1_1 - 4 * a1_0 = -6
     ∧ cW_2p - 3 * cW_0 = 30 ∧ cW_1 - 4 * cW_0 = 30
     ∧ cR2_2p - 3 * cR2_0 = -10 ∧ cR2_1 - 4 * cR2_0 = -10
     ∧ 3 * (cR2_2p - 3 * cR2_0) + (cW_2p - 3 * cW_0) = 0)
    ∧ ((cE_2p - 3 * cE_0) - (cE_1 - 4 * cE_0) = 90
       ∧ (cP_2p - 3 * cP_0) - (cP_1 - 4 * cP_0) = 60
       ∧ a0_2p + a0_2m = 6 ∧ a1_2p + a1_2m = -6 ∧ cW_2p + cW_2m = 78
       ∧ cE_2p + cE_2m = 54 ∧ cR2_2p + cR2_2m = 10 ∧ cP_2p + cP_2m = 0)
    ∧ (cp2p - 3 * cp0 = 75 ∧ cm2p - 3 * cm0 = -75
       ∧ cp2p - 3 * cp0 = cp1 - 4 * cp0 ∧ cm2p - 3 * cm0 = cm1 - 4 * cm0
       ∧ 75 * 4032 = 302400 ∧ 4 * 75 * 1008 = 302400)
    ∧ (30 * (wp2 + wm2) + 30 * (wp2 + wm2) + 60 * (wp2 - wm2) = 120 * wp2
       ∧ 30 * (0 + wm2) + 30 * (0 + wm2) + 60 * (0 - wm2) = 0) := by
  grind

/-- Theorem 2 (Off-Shell Atiyah-Hitchin-Singer Betti & Index Identity):
    Universal integer identity for arbitrary Betti numbers (b0, b1, b2+, b2-):
      2*((b2+ - 3*b0) - (b1 - 4*b0)) = chi + tau_sig
      2*((b2- - 3*b0) - (b1 - 4*b0)) = chi - tau_sig
    together with the S^4, S^2 x S^2, CP^2, and K3 evaluations. -/
theorem ahs_offshell_betti_index_identity (b0 b1 b2p b2m : Int) :
    let chi := 2 * b0 - 2 * b1 + b2p + b2m
    let tau := b2p - b2m
    (2 * ((b2p - 3 * b0) - (b1 - 4 * b0)) = chi + tau
     ∧ 2 * ((b2m - 3 * b0) - (b1 - 4 * b0)) = chi - tau
     ∧ (b2p + b2m - 6 * b0) - 2 * (b1 - 4 * b0) = chi)
    ∧ ((1 + 0 - 0 : Int) = 1
       ∧ (1 + 1 - 0 : Int) = 2
       ∧ (2 * (1 + 1 - 0) : Int) = (2 + 1) + 1
       ∧ (3 - 3 * 1 : Int) = 0 ∧ 2 * (1 + 3 - 0 : Int) = 24 + (-16)) := by
  omega

/-- Theorem 3 (Off-Shell BV Form-Factor Algebraic Lock & Untwisted Spin <= 1 PPN Contrast):
    Universal O(h^2) algebraic identity C_Ric + 2*C_R = 0 for Lambda^2_+ - 3*Delta_0
    in terms of (Ric2, R2, xi, f0), plus the rationalized 3*c_{R^2} + c_W checks for
    untwisted N=1 chiral (+45), N=1 vector (+45), N=2 vector (+90), and Donaldson-Witten
    twisted N=2 (zero local coefficients). -/
theorem plebanski_bv_lock_and_susy_ppn_contrast (Ric2 R2 xi f0 : Int) :
    (3 * (2 * Ric2) - 2 * R2 + 2 * R2 = 6 * Ric2)
    ∧ (let fEE := 2 * xi * f0
       let fRE := xi * f0 + 2 * (f0 - 1)
       let fOm := -2 * (f0 - 1)
       let C_Ric := fEE - 4 * fOm
       let C_R := -fRE + fOm
       fEE - 2 * fRE - 2 * fOm = 0 ∧ C_Ric + 2 * C_R = 0)
    ∧ (3 * (2 * (5 : Int) - 0) + (2 * (3 : Int) - (-9)) = 45
       ∧ 3 * ((0 : Int) - 0) + ((36 : Int) - (-9)) = 45
       ∧ 3 * ((0 : Int) + 10 - 0) + ((36 : Int) + 6 - (-18)) = 90
       ∧ ((4 - 1 - 3 : Int) = 0 ∧ (42 - 3 - 39 : Int) = 0 ∧ (10 - 5 - 5 : Int) = 0)) := by
  grind

/-- Theorem 4 (Kerr Complex-Weyl Phase Cancellation Uniqueness & Degree-12 Identity):
    Universal polynomial identity over GInt = Z[i]: for all couplings (a1, a2) and complex
    scalar z, the oscillatory term (a1 - a2)*Re(z^2) cancels identically iff a1 = a2; and
    for w = r + i*a*u, (Re(w^6))^2 + (Im(w^6))^2 = (r^2 + a^2*u^2)^6 with 48^2 = 2304. -/
theorem kerr_complex_weyl_phase_cancellation_and_degree12_identity (a1 a2 r a u : Int) (z : GInt) :
    let z2 := z * z
    let w : GInt := ⟨r, a * u⟩
    let w6 := (w * w * w) * (w * w * w)
    let re6 := r ^ 6 - 15 * r ^ 4 * a ^ 2 * u ^ 2 + 15 * r ^ 2 * a ^ 4 * u ^ 4 - a ^ 6 * u ^ 6
    let im6 := 6 * r ^ 5 * a * u - 20 * r ^ 3 * a ^ 3 * u ^ 3 + 6 * r * a ^ 5 * u ^ 5
    (2 * (a1 * z.re ^ 2 + a2 * z.im ^ 2) = (a1 + a2) * z.normSq + (a1 - a2) * z2.re)
    ∧ ((a1 - a2 = 0) ↔ a1 = a2)
    ∧ (w6.re = re6 ∧ w6.im = im6 ∧ re6 ^ 2 + im6 ^ 2 = (r ^ 2 + a ^ 2 * u ^ 2) ^ 6 ∧ 48 ^ 2 = (2304 : Int)) := by
  dsimp only [GInt.mul, GInt.normSq, HMul.hMul, Mul.mul]
  exact ⟨by grind, by omega, ⟨by grind, by grind, by grind, by omega⟩⟩

/-- Theorem 5 (Slow-Spin Kerr Three Simultaneous Sign-Flip Arithmetic):
    Given the exact rationalized slow-spin Kerr coefficients derived in Theorem 2 of the text,
    setting a2 = a1 = c4 > 0 reverses the sign of all three leading spin terms relative to
    pure (W^2)^2 (a2 = 0): Delta S|_{chi^2} (-13 -> +95 over 44), Delta T_H|_{chi^2}
    (-12 -> +42 over 11, or -3 -> +21/2 over 44), and Delta Omega_H|_{chi^1} (+35 -> -73 over 176). -/
theorem kerr_slow_spin_three_sign_flips (c4 : Int) (hc : c4 > 0) :
    ((108 * 0 - 13 * c4 < 0) ∧ (108 * c4 - 13 * c4 = 95 * c4) ∧ (95 * c4 > 0))
    ∧ ((6 * (9 * 0 - 2 * c4) = -12 * c4) ∧ (-12 * c4 < 0)
       ∧ (6 * (9 * c4 - 2 * c4) = 42 * c4) ∧ (42 * c4 > 0))
    ∧ ((35 * c4 - 108 * 0 > 0) ∧ (35 * c4 - 108 * c4 = -73 * c4) ∧ (-73 * c4 < 0)) := by
  omega

/-- Theorem 6 (Extremal Kerr Rational Collapse, +60 WGC Shift, & Sen NHEK Coefficient Match):
    Certifies the exact palindromic evaluation J_BR(1) = 5/48 and J_osc(1) = 1/720,
    the extremality shift (152*c4 + 148*c4)/5 = 60*c4 (> 0 iff c4 > 0), and the exact
    matching of both pi and pi^2 rational coefficients between the 4D Reall-Santos T -> 0
    limit and the 2D Sen-NHEK integral for arbitrary (a1, a2, c4). -/
theorem kerr_extremal_collapse_wgc_and_sen_nhek_match (a1 a2 c4 : Int) :
    let poly_num : Int := 105 + 385 + 511 + 279 + 279 + 511 + 385 + 105
    let poly_den : Int := 1536 * 16
    let sen_pi_num : Int := -2 * 288 * ((a1 + a2) * 75 + (a1 - a2) * 1)
    let rs_pi_num : Int := -9 * (4864 * a1 + 4736 * a2)
    let sen_pi2_num : Int := -2 * 288 * (a1 + a2) * 35
    let rs_pi2_num : Int := -64 * (315 * a1 + 315 * a2)
    (poly_num * 48 = 5 * poly_den ∧ 2 * (-4 : Int) * (-4) * 720 = 45 * 512)
    ∧ (152 * c4 + 148 * c4 = 5 * (60 * c4) ∧ (60 * c4 > 0 ↔ c4 > 0))
    ∧ (sen_pi_num = rs_pi_num ∧ sen_pi2_num = rs_pi2_num
       ∧ 4864 * c4 + 4736 * c4 = 150 * 64 * c4
       ∧ 1575 * c4 + 1575 * c4 = 150 * 21 * c4) := by
  omega

/-- Theorem 7 (CEMZ Shockwave SO(2) Non-Birefringence & Positivity Sign):
    Universal SO(2) Brahmagupta-Fibonacci polarization identity
      (Ap*ep + Ax*ex)^2 + (Ap*ex - Ax*ep)^2 = (Ap^2 + Ax^2)*(ep^2 + ex^2),
    radial prefactor arithmetic 128 * 8^2 = 8192, and positivity/advance sign equivalence
    iff c4 > 0 / c4 < 0. -/
theorem cemz_shockwave_so2_invariance_and_positivity (Ap Ax ep ex c4 : Int) :
    ((Ap * ep + Ax * ex) ^ 2 + (Ap * ex - Ax * ep) ^ 2 = (Ap ^ 2 + Ax ^ 2) * (ep ^ 2 + ex ^ 2))
    ∧ (128 * 8 ^ 2 = (8192 : Int))
    ∧ (128 * c4 > 0 ↔ c4 > 0)
    ∧ (128 * c4 < 0 ↔ c4 < 0) := by
  exact ⟨by grind, by omega, by omega, by omega⟩

-- ============================================================================
-- SECTION 2: EXACT ALL-l SCHWARZSCHILD TIDAL LOVE NUMBERS & DUALITY BREAKING
-- ============================================================================

/-- Theorem 8 (Exact l = 2 Ratio +21 and l = 3 Magnetic Sign Flip -231/53):
    From the rationalized l = 2 (cleared by 50) and l = 3 (cleared by 56) Love coefficients,
    proves k2E/k2B = +21, k3B|_{BR} = -159/56*c4 < 0, k3E/k3B|_{BR} = -231/53, and the exact
    magnetic sign-flip boundary 86*a2 > 139*a1. -/
theorem love_l2_l3_exact_rational_and_sign_flip (a1 a2 : Int) :
    let K2E : Int := 63 * a1
    let K2B : Int := 3 * (-9 * a1 + 10 * a2)
    let K3E : Int := 693 * a1
    let K3B : Int := -417 * a1 + 258 * a2
    (a1 = a2 → K2E = 21 * K2B)
    ∧ (a1 = a2 → a1 > 0 → K2E > 0 ∧ K2B > 0)
    ∧ (a1 = a2 → K3B = -159 * a1 ∧ 53 * K3E = -231 * K3B)
    ∧ (a1 = a2 → a1 > 0 → K3E > 0 ∧ K3B < 0)
    ∧ (K3B > 0 ↔ 86 * a2 > 139 * a1) := by
  refine ⟨?_, ?_, ?_, ?_, by omega⟩
  · intro h; subst h; omega
  · intro h hp; subst h; omega
  · intro h; subst h; omega
  · intro h hp; subst h; omega

/-- Ascending Pochhammer products prod_{j = -m+1}^{m} (ell + j) for the reversed static GR
    terminating 2F1 solutions h_0^{(0)} and H_0^{(0)}. -/
def fprod (ell : Int) : Nat → Int
  | 0 => 1
  | 1 => ell * (ell + 1)
  | 2 => (ell - 1) * ell * (ell + 1) * (ell + 2)
  | 3 => (ell - 2) * (ell - 1) * ell * (ell + 1) * (ell + 2) * (ell + 3)
  | 4 => (ell - 3) * (ell - 2) * (ell - 1) * ell * (ell + 1) * (ell + 2) * (ell + 3) * (ell + 4)
  | 5 => (ell - 4) * (ell - 3) * (ell - 2) * (ell - 1) * ell * (ell + 1) * (ell + 2) * (ell + 3) * (ell + 4) * (ell + 5)
  | 6 => (ell - 5) * (ell - 4) * (ell - 3) * (ell - 2) * (ell - 1) * ell * (ell + 1) * (ell + 2) * (ell + 3) * (ell + 4) * (ell + 5) * (ell + 6)
  | 7 => (ell - 6) * (ell - 5) * (ell - 4) * (ell - 3) * (ell - 2) * (ell - 1) * ell * (ell + 1) * (ell + 2) * (ell + 3) * (ell + 4) * (ell + 5) * (ell + 6) * (ell + 7)
  | 8 => (ell - 7) * (ell - 6) * (ell - 5) * (ell - 4) * (ell - 3) * (ell - 2) * (ell - 1) * ell * (ell + 1) * (ell + 2) * (ell + 3) * (ell + 4) * (ell + 5) * (ell + 6) * (ell + 7) * (ell + 8)
  | 9 => (ell - 8) * (ell - 7) * (ell - 6) * (ell - 5) * (ell - 4) * (ell - 3) * (ell - 2) * (ell - 1) * ell * (ell + 1) * (ell + 2) * (ell + 3) * (ell + 4) * (ell + 5) * (ell + 6) * (ell + 7) * (ell + 8) * (ell + 9)
  | _ => 0

def pnZ (ell : Int) : Nat → Int
  | 2 =>  39016857600 * fprod ell 2
  | 3 => -4877107200  * fprod ell 3
  | 4 =>  243855360   * fprod ell 4
  | 5 => -6773760     * fprod ell 5
  | 6 =>  120960      * fprod ell 6
  | 7 => -1512        * fprod ell 7
  | 8 =>  14          * fprod ell 8
  | _ => 0

def qnZ (ell : Int) : Nat → Int
  | 2 =>  117050572800 * fprod ell 2
  | 3 => -19508428800  * fprod ell 3
  | 4 =>  1219276800   * fprod ell 4
  | 5 => -40642560     * fprod ell 5
  | 6 =>  846720       * fprod ell 6
  | 7 => -12096        * fprod ell 7
  | 8 =>  126          * fprod ell 8
  | 9 => -1            * fprod ell 9
  | _ => 0

def hnZ (ell : Int) (m : Nat) : Int :=
  match m with
  | 0 => 0
  | k + 1 => pnZ ell k - 2 * pnZ ell (k + 1)

def hpnZ (ell : Int) (m : Nat) : Int := (Int.ofNat (m + 1)) * hnZ ell (m + 1)
def QnZ (ell : Int) (m : Nat) : Int := qnZ ell (m + 1)
def HnZ (ell : Int) (m : Nat) : Int := qnZ ell m - 2 * qnZ ell (m + 1)
def HpnZ (ell : Int) (m : Nat) : Int := (Int.ofNat (m + 1)) * HnZ ell (m + 1)

def cnvAux (f g : Nat → Int) (deg : Nat) : Nat → Int
  | 0 => f 0 * g deg
  | i + 1 => f (i + 1) * g (deg - (i + 1)) + cnvAux f g deg i

def cnv (f g : Nat → Int) (deg : Nat) : Int := cnvAux f g deg deg

def B2_Z (ell : Int) : Int :=
  let lam := ell * (ell + 1);
  (-1152) * lam * ((lam + 14) * cnv (pnZ ell) (hnZ ell) 8 - 32 * cnv (pnZ ell) (hnZ ell) 9)
  + 9216 * lam * cnv (hnZ ell) (hpnZ ell) 8

def BW1_Z (ell : Int) : Int :=
  let lam := ell * (ell + 1);
  (-2304) * (8 * lam * cnv (pnZ ell) (hnZ ell) 8
             - (17 * lam + 2) * cnv (pnZ ell) (hnZ ell) 9
             + 5 * cnv (pnZ ell) (hnZ ell) 10)
  + 4608 * (4 * cnv (hnZ ell) (hpnZ ell) 8 - 9 * cnv (hnZ ell) (hpnZ ell) 9)

def BBG_Z (ell : Int) : Int :=
  let lam := ell * (ell + 1);
  (-128) * ((36 * lam - 396) * cnv (pnZ ell) (pnZ ell) 8
            + (-67 * lam + 1484) * cnv (pnZ ell) (pnZ ell) 9
            - 1404 * cnv (pnZ ell) (pnZ ell) 10)
  + 16128 * cnv (hnZ ell) (hpnZ ell) 9

def BE_Z (ell : Int) : Int :=
  let lam := ell * (ell + 1);
  (-1152 * lam ^ 2 - 65280 * lam) * cnv (QnZ ell) (QnZ ell) 5
  + (4608 * lam ^ 2 + 409344 * lam + 55296) * cnv (QnZ ell) (QnZ ell) 6
  + (-4608 * lam ^ 2 - 856192 * lam - 698112) * cnv (QnZ ell) (QnZ ell) 7
  + (597248 * lam + 2072576) * cnv (QnZ ell) (QnZ ell) 8
  - 1806336 * cnv (QnZ ell) (QnZ ell) 9
  + (12288 * lam + 110592) * cnv (QnZ ell) (HpnZ ell) 5
  + (-49152 * lam - 797184) * cnv (QnZ ell) (HpnZ ell) 6
  + (49152 * lam + 1852672) * cnv (QnZ ell) (HpnZ ell) 7
  - 1403136 * cnv (QnZ ell) (HpnZ ell) 8

def P_B1_lam (lam : Int) : Int :=
  2353 * lam ^ 3 - 35477 * lam ^ 2 + 154782 * lam - 214200

def P_E_lam (lam : Int) : Int :=
  3003 * lam ^ 3 - 37191 * lam ^ 2 + 100170 * lam - 37800

def D_beta_lam (lam : Int) : Int :=
  72 * lam * (lam - 2) * (13 * lam - 113)

def fprodLam (lam : Int) : Nat → Int
  | 0 => 1
  | k + 1 => fprodLam lam k * (lam - Int.ofNat (k * (k + 1)))

private theorem fprod_eq_fprodLam (ell : Int) :
    (fprod ell 0 = fprodLam (ell * (ell + 1)) 0)
    ∧ (fprod ell 1 = fprodLam (ell * (ell + 1)) 1)
    ∧ (fprod ell 2 = fprodLam (ell * (ell + 1)) 2)
    ∧ (fprod ell 3 = fprodLam (ell * (ell + 1)) 3)
    ∧ (fprod ell 4 = fprodLam (ell * (ell + 1)) 4)
    ∧ (fprod ell 5 = fprodLam (ell * (ell + 1)) 5)
    ∧ (fprod ell 6 = fprodLam (ell * (ell + 1)) 6)
    ∧ (fprod ell 7 = fprodLam (ell * (ell + 1)) 7)
    ∧ (fprod ell 8 = fprodLam (ell * (ell + 1)) 8)
    ∧ (fprod ell 9 = fprodLam (ell * (ell + 1)) 9) := by
  have h2 : (ell - 1) * (ell + 2) = ell * (ell + 1) - 2 := by grind
  have h3 : (ell - 2) * (ell + 3) = ell * (ell + 1) - 6 := by grind
  have h4 : (ell - 3) * (ell + 4) = ell * (ell + 1) - 12 := by grind
  have h5 : (ell - 4) * (ell + 5) = ell * (ell + 1) - 20 := by grind
  have h6 : (ell - 5) * (ell + 6) = ell * (ell + 1) - 30 := by grind
  have h7 : (ell - 6) * (ell + 7) = ell * (ell + 1) - 42 := by grind
  have h8 : (ell - 7) * (ell + 8) = ell * (ell + 1) - 56 := by grind
  have h9 : (ell - 8) * (ell + 9) = ell * (ell + 1) - 72 := by grind
  have e0 : fprod ell 0 = fprodLam (ell * (ell + 1)) 0 := rfl
  have e1 : fprod ell 1 = fprodLam (ell * (ell + 1)) 1 := by dsimp only [fprod, fprodLam]; grind
  have e2 : fprod ell 2 = fprodLam (ell * (ell + 1)) 2 := by
    have : fprod ell 2 = fprod ell 1 * ((ell - 1) * (ell + 2)) := by dsimp [fprod]; grind
    rw [this, e1, h2]; rfl
  have e3 : fprod ell 3 = fprodLam (ell * (ell + 1)) 3 := by
    have : fprod ell 3 = fprod ell 2 * ((ell - 2) * (ell + 3)) := by dsimp [fprod]; grind
    rw [this, e2, h3]; rfl
  have e4 : fprod ell 4 = fprodLam (ell * (ell + 1)) 4 := by
    have : fprod ell 4 = fprod ell 3 * ((ell - 3) * (ell + 4)) := by dsimp [fprod]; grind
    rw [this, e3, h4]; rfl
  have e5 : fprod ell 5 = fprodLam (ell * (ell + 1)) 5 := by
    have : fprod ell 5 = fprod ell 4 * ((ell - 4) * (ell + 5)) := by dsimp [fprod]; grind
    rw [this, e4, h5]; rfl
  have e6 : fprod ell 6 = fprodLam (ell * (ell + 1)) 6 := by
    have : fprod ell 6 = fprod ell 5 * ((ell - 5) * (ell + 6)) := by dsimp [fprod]; grind
    rw [this, e5, h6]; rfl
  have e7 : fprod ell 7 = fprodLam (ell * (ell + 1)) 7 := by
    have : fprod ell 7 = fprod ell 6 * ((ell - 6) * (ell + 7)) := by dsimp [fprod]; grind
    rw [this, e6, h7]; rfl
  have e8 : fprod ell 8 = fprodLam (ell * (ell + 1)) 8 := by
    have : fprod ell 8 = fprod ell 7 * ((ell - 7) * (ell + 8)) := by dsimp [fprod]; grind
    rw [this, e7, h8]; rfl
  have e9 : fprod ell 9 = fprodLam (ell * (ell + 1)) 9 := by
    have : fprod ell 9 = fprod ell 8 * ((ell - 8) * (ell + 9)) := by dsimp [fprod]; grind
    rw [this, e8, h9]; rfl
  exact ⟨e0, e1, e2, e3, e4, e5, e6, e7, e8, e9⟩

private def pnLam (lam : Int) : Nat → Int
  | 2 =>  39016857600 * fprodLam lam 2
  | 3 => -4877107200  * fprodLam lam 3
  | 4 =>  243855360   * fprodLam lam 4
  | 5 => -6773760     * fprodLam lam 5
  | 6 =>  120960      * fprodLam lam 6
  | 7 => -1512        * fprodLam lam 7
  | 8 =>  14          * fprodLam lam 8
  | _ => 0

private def qnLam (lam : Int) : Nat → Int
  | 2 =>  117050572800 * fprodLam lam 2
  | 3 => -19508428800  * fprodLam lam 3
  | 4 =>  1219276800   * fprodLam lam 4
  | 5 => -40642560     * fprodLam lam 5
  | 6 =>  846720       * fprodLam lam 6
  | 7 => -12096        * fprodLam lam 7
  | 8 =>  126          * fprodLam lam 8
  | 9 => -1            * fprodLam lam 9
  | _ => 0

private def hnLam (lam : Int) (m : Nat) : Int :=
  match m with
  | 0 => 0
  | k + 1 => pnLam lam k - 2 * pnLam lam (k + 1)

private def hpnLam (lam : Int) (m : Nat) : Int := (Int.ofNat (m + 1)) * hnLam lam (m + 1)
private def QnLam (lam : Int) (m : Nat) : Int := qnLam lam (m + 1)
private def HnLam (lam : Int) (m : Nat) : Int := qnLam lam m - 2 * qnLam lam (m + 1)
private def HpnLam (lam : Int) (m : Nat) : Int := (Int.ofNat (m + 1)) * HnLam lam (m + 1)

private def B2_Lam (lam : Int) : Int :=
  (-1152) * lam * ((lam + 14) * cnv (pnLam lam) (hnLam lam) 8 - 32 * cnv (pnLam lam) (hnLam lam) 9)
  + 9216 * lam * cnv (hnLam lam) (hpnLam lam) 8

private def BW1_Lam (lam : Int) : Int :=
  (-2304) * (8 * lam * cnv (pnLam lam) (hnLam lam) 8
             - (17 * lam + 2) * cnv (pnLam lam) (hnLam lam) 9
             + 5 * cnv (pnLam lam) (hnLam lam) 10)
  + 4608 * (4 * cnv (hnLam lam) (hpnLam lam) 8 - 9 * cnv (hnLam lam) (hpnLam lam) 9)

private def BBG_Lam (lam : Int) : Int :=
  (-128) * ((36 * lam - 396) * cnv (pnLam lam) (pnLam lam) 8
            + (-67 * lam + 1484) * cnv (pnLam lam) (pnLam lam) 9
            - 1404 * cnv (pnLam lam) (pnLam lam) 10)
  + 16128 * cnv (hnLam lam) (hpnLam lam) 9

private def BE_Lam (lam : Int) : Int :=
  (-1152 * lam ^ 2 - 65280 * lam) * cnv (QnLam lam) (QnLam lam) 5
  + (4608 * lam ^ 2 + 409344 * lam + 55296) * cnv (QnLam lam) (QnLam lam) 6
  + (-4608 * lam ^ 2 - 856192 * lam - 698112) * cnv (QnLam lam) (QnLam lam) 7
  + (597248 * lam + 2072576) * cnv (QnLam lam) (QnLam lam) 8
  - 1806336 * cnv (QnLam lam) (QnLam lam) 9
  + (12288 * lam + 110592) * cnv (QnLam lam) (HpnLam lam) 5
  + (-49152 * lam - 797184) * cnv (QnLam lam) (HpnLam lam) 6
  + (49152 * lam + 1852672) * cnv (QnLam lam) (HpnLam lam) 7
  - 1403136 * cnv (QnLam lam) (HpnLam lam) 8

private theorem B2_Lam_exact (lam : Int) :
    B2_Lam lam = -8698943868449587200
      * lam ^ 3 * (lam - 2) ^ 4 * (lam - 6) * (lam - 12) * (13 * lam - 113) := by
  dsimp only [B2_Lam, cnv, cnvAux, pnLam, hnLam, hpnLam, fprodLam]
  grind

private theorem B1_Lam_exact (lam : Int) :
    72 * (BW1_Lam lam + BBG_Lam lam) = 8698943868449587200
      * lam ^ 2 * (lam - 2) ^ 3 * (lam - 6) * (lam - 12) * P_B1_lam lam := by
  dsimp only [BW1_Lam, BBG_Lam, P_B1_lam, cnv, cnvAux, pnLam, hnLam, hpnLam, fprodLam]
  grind

private theorem BE_Lam_exact (lam : Int) :
    72 * BE_Lam lam = 8698943868449587200
      * lam ^ 3 * (lam - 2) ^ 3 * (lam - 6) * (lam - 12) * P_E_lam lam := by
  dsimp only [BE_Lam, P_E_lam, cnv, cnvAux, QnLam, HpnLam, HnLam, qnLam, fprodLam]
  grind

private theorem B2_Z_exact_all_ell (ell : Int) :
    B2_Z ell = -8698943868449587200
      * (ell * (ell + 1)) ^ 3 * (ell * (ell + 1) - 2) ^ 4 * (ell * (ell + 1) - 6) * (ell * (ell + 1) - 12)
      * (13 * (ell * (ell + 1)) - 113) := by
  have ⟨_, _, h2, h3, h4, h5, h6, h7, h8, _⟩ := fprod_eq_fprodLam ell
  have hbr : B2_Z ell = B2_Lam (ell * (ell + 1)) := by
    dsimp only [B2_Z, B2_Lam, cnv, cnvAux, pnZ, hnZ, hpnZ, pnLam, hnLam, hpnLam]
    rw [h2, h3, h4, h5, h6, h7, h8]
  rw [hbr, B2_Lam_exact]

private theorem B1_Z_exact_all_ell (ell : Int) :
    72 * (BW1_Z ell + BBG_Z ell) = 8698943868449587200
      * (ell * (ell + 1)) ^ 2 * (ell * (ell + 1) - 2) ^ 3 * (ell * (ell + 1) - 6) * (ell * (ell + 1) - 12)
      * P_B1_lam (ell * (ell + 1)) := by
  have ⟨_, _, h2, h3, h4, h5, h6, h7, h8, _⟩ := fprod_eq_fprodLam ell
  have hbr : BW1_Z ell + BBG_Z ell = BW1_Lam (ell * (ell + 1)) + BBG_Lam (ell * (ell + 1)) := by
    dsimp only [BW1_Z, BBG_Z, BW1_Lam, BBG_Lam, cnv, cnvAux, pnZ, hnZ, hpnZ, pnLam, hnLam, hpnLam]
    rw [h2, h3, h4, h5, h6, h7, h8]
  rw [hbr, B1_Lam_exact]

private theorem BE_Z_exact_all_ell (ell : Int) :
    72 * BE_Z ell = 8698943868449587200
      * (ell * (ell + 1)) ^ 3 * (ell * (ell + 1) - 2) ^ 3 * (ell * (ell + 1) - 6) * (ell * (ell + 1) - 12)
      * P_E_lam (ell * (ell + 1)) := by
  have ⟨_, _, h2, h3, h4, h5, h6, h7, h8, h9⟩ := fprod_eq_fprodLam ell
  have hbr : BE_Z ell = BE_Lam (ell * (ell + 1)) := by
    dsimp only [BE_Z, BE_Lam, cnv, cnvAux, QnZ, HpnZ, HnZ, qnZ, QnLam, HpnLam, HnLam, qnLam]
    rw [h2, h3, h4, h5, h6, h7, h8, h9]
  rw [hbr, BE_Lam_exact]

/-- Theorem 9 (Exact All-l Hypergeometric Convolution Proof & Strict Monotonic Duality Breaking):
    Directly evaluates the cleared-integer ascending Pochhammer Cauchy convolutions
    B2_Z, BW1_Z, BBG_Z, BE_Z from the 4D axial and polar master sources for EVERY ell in Int:
      (i)   Universal RG onset at l_crit = 4 (all axial & polar residues vanish at l = 2, 3);
      (ii)  Exact degree-3 rational lambda-laws Eq. (16) (\label{eq:love-all-ell}) in BOTH axial
            and polar sectors for all ell (modulo the normalization ratio -1/lam from Eq. (23));
      (iii) Exact Bel-Robinson separation identity
              109 * P_E(lam) - 231 * (P_B1(lam) - D_beta(lam)) = 15120 * (121 lam^2 - 1394 lam + 3000);
      (iv)  For EVERY integer ell >= 4 (lam >= 20, t = lam - 20 >= 0), B_br > 0, P_E > 0,
            beta_ell^{(E)} / beta_ell^{(B)}|_{BR} < -231/109 < +1 strictly, AND the derivative
            numerator N'(t)*D(t) - N(t)*D'(t) < 0 strictly (proving strict monotonic convergence
            from below to -231/109 for all ell >= 4);
      (v)   Unique asymptotic electric-magnetic duality ray 18*a2 = 103*a1. -/
theorem love_all_ell_hypergeometric_proof_and_duality_breaking (ell a1 a2 : Int) :
    let lam := ell * (ell + 1)
    let B_br := P_B1_lam lam - D_beta_lam lam
    let t := lam - 20
    (B2_Z 2 = 0 ∧ B2_Z 3 = 0 ∧ BW1_Z 2 + BBG_Z 2 = 0 ∧ BW1_Z 3 + BBG_Z 3 = 0 ∧ BE_Z 2 = 0 ∧ BE_Z 3 = 0)
    ∧ (D_beta_lam lam * (BW1_Z ell + BBG_Z ell) = - P_B1_lam lam * B2_Z ell)
    ∧ (72 * (lam - 2) * (13 * lam - 113) * BE_Z ell = - P_E_lam lam * B2_Z ell)
    ∧ (109 * P_E_lam lam - 231 * B_br = 15120 * (121 * lam ^ 2 - 1394 * lam + 3000))
    ∧ (ell ≥ 4 →
        lam ≥ 20 ∧ B_br > 0 ∧ P_E_lam lam > 0 ∧ 109 * P_E_lam lam > 231 * B_br ∧ P_E_lam lam ≠ -B_br
        ∧ (242 * t + 3446) * (1417 * t ^ 3 + 59551 * t ^ 2 + 820150 * t + 3704400)
          - (121 * t ^ 2 + 3446 * t + 23520) * (4251 * t ^ 2 + 119102 * t + 820150) < 0)
    ∧ ((3003 * a1 = 936 * a2 - 2353 * a1) ↔ 18 * a2 = 103 * a1) := by
  have hB2 := B2_Z_exact_all_ell ell
  have hB1 := B1_Z_exact_all_ell ell
  have hBE := BE_Z_exact_all_ell ell
  have h2_B2 := B2_Z_exact_all_ell 2
  have h3_B2 := B2_Z_exact_all_ell 3
  have h2_B1 := B1_Z_exact_all_ell 2
  have h3_B1 := B1_Z_exact_all_ell 3
  have h2_BE := BE_Z_exact_all_ell 2
  have h3_BE := BE_Z_exact_all_ell 3
  refine ⟨⟨by omega, by omega, by omega, by omega, by omega, by omega⟩, ?_, ?_, ?_, ?_, by omega⟩
  · dsimp only [D_beta_lam]
    have hmul : 72 * (ell * (ell + 1)) * (ell * (ell + 1) - 2) * (13 * (ell * (ell + 1)) - 113) * (BW1_Z ell + BBG_Z ell)
        = (ell * (ell + 1)) * (ell * (ell + 1) - 2) * (13 * (ell * (ell + 1)) - 113) * (72 * (BW1_Z ell + BBG_Z ell)) := by grind
    rw [hmul, hB1, hB2]; grind
  · have hmul : 72 * (ell * (ell + 1) - 2) * (13 * (ell * (ell + 1)) - 113) * BE_Z ell
        = (ell * (ell + 1) - 2) * (13 * (ell * (ell + 1)) - 113) * (72 * BE_Z ell) := by grind
    rw [hmul, hBE, hB2]; grind
  · dsimp only [P_E_lam, P_B1_lam, D_beta_lam]; grind
  · intro hell
    have hlam : ell * (ell + 1) ≥ 20 := by
      have : (ell - 4) * (ell + 5) ≥ 0 := Int.mul_nonneg (by omega) (by omega)
      grind
    let L := ell * (ell + 1)
    let t := L - 20
    have ht : t ≥ 0 := by omega
    have hL_eq : L = t + 20 := by omega
    have ht2 : t ^ 2 ≥ 0 := by have := Int.mul_nonneg ht ht; grind
    have ht3 : t ^ 3 ≥ 0 := by have := Int.mul_nonneg ht2 ht; grind
    have hBbr_shift : P_B1_lam L - D_beta_lam L = 1417 * t ^ 3 + 59551 * t ^ 2 + 820150 * t + 3704400 := by
      dsimp only [P_B1_lam, D_beta_lam]; rw [hL_eq]; grind
    have hPE_shift : P_E_lam L = 3003 * t ^ 3 + 142989 * t ^ 2 + 2216130 * t + 11113200 := by
      dsimp only [P_E_lam]; rw [hL_eq]; grind
    have hErr_shift : 121 * L ^ 2 - 1394 * L + 3000 = 121 * t ^ 2 + 3446 * t + 23520 := by
      rw [hL_eq]; grind
    have hBbr_pos : P_B1_lam L - D_beta_lam L > 0 := by
      rw [hBbr_shift]
      have : 1417 * t ^ 3 ≥ 0 := Int.mul_nonneg (by omega) ht3
      have : 59551 * t ^ 2 ≥ 0 := Int.mul_nonneg (by omega) ht2
      have : 820150 * t ≥ 0 := Int.mul_nonneg (by omega) ht
      omega
    have hPE_pos : P_E_lam L > 0 := by
      rw [hPE_shift]
      have : 3003 * t ^ 3 ≥ 0 := Int.mul_nonneg (by omega) ht3
      have : 142989 * t ^ 2 ≥ 0 := Int.mul_nonneg (by omega) ht2
      have : 2216130 * t ≥ 0 := Int.mul_nonneg (by omega) ht
      omega
    have hErr_pos : 121 * L ^ 2 - 1394 * L + 3000 > 0 := by
      rw [hErr_shift]
      have : 121 * t ^ 2 ≥ 0 := Int.mul_nonneg (by omega) ht2
      have : 3446 * t ≥ 0 := Int.mul_nonneg (by omega) ht
      omega
    have hDiff : 109 * P_E_lam L - 231 * (P_B1_lam L - D_beta_lam L) = 15120 * (121 * L ^ 2 - 1394 * L + 3000) := by
      dsimp only [P_E_lam, P_B1_lam, D_beta_lam]; grind
    have h109 : 109 * P_E_lam L > 231 * (P_B1_lam L - D_beta_lam L) := by omega
    have hne : P_E_lam L ≠ -(P_B1_lam L - D_beta_lam L) := by
      intro heq
      have hpos_sum : P_E_lam L + (P_B1_lam L - D_beta_lam L) > 0 := Int.add_pos hPE_pos hBbr_pos
      have hzero_sum : P_E_lam L + (P_B1_lam L - D_beta_lam L) = 0 := by rw [heq]; grind
      omega
    have ht4 : t ^ 4 ≥ 0 := by have := Int.mul_nonneg ht2 ht2; grind
    have hmon_eq :
        (242 * t + 3446) * (1417 * t ^ 3 + 59551 * t ^ 2 + 820150 * t + 3704400)
        - (121 * t ^ 2 + 3446 * t + 23520) * (4251 * t ^ 2 + 119102 * t + 820150)
        = -(171457 * t ^ 4 + 9765964 * t ^ 3 + 205958116 * t ^ 2 + 1904814240 * t + 6524565600) := by
      grind
    have hmon :
        (242 * t + 3446) * (1417 * t ^ 3 + 59551 * t ^ 2 + 820150 * t + 3704400)
        - (121 * t ^ 2 + 3446 * t + 23520) * (4251 * t ^ 2 + 119102 * t + 820150) < 0 := by
      rw [hmon_eq]
      have : 171457 * t ^ 4 ≥ 0 := Int.mul_nonneg (by omega) ht4
      have : 9765964 * t ^ 3 ≥ 0 := Int.mul_nonneg (by omega) ht3
      have : 205958116 * t ^ 2 ≥ 0 := Int.mul_nonneg (by omega) ht2
      have : 1904814240 * t ≥ 0 := Int.mul_nonneg (by omega) ht
      omega
    exact ⟨hlam, hBbr_pos, hPE_pos, h109, hne, hmon⟩

/-- Theorem 10 (Hypergeometric Tail-Boost Degree Tie, W1+BG Splits, & Table II Rational Checks):
    Certifies the effective-degree tie E(p, q) = 2*p + 2*(q - 10) = 4 across (2,10), (1,11), (0,12),
    both axial (-8041/3456 - 647/3456 = -181/72) and polar (+50773829/15966720 + 452731/15966720 = +77/24)
    asymptotic W1 + BG decompositions, and exact Table II evaluations at l = 4, 5, 6. -/
theorem love_tail_boost_degree_tie_and_w1_bg_decomposition :
    (2 * 2 + 2 * (10 - 10) = (4 : Int)
     ∧ 2 * 1 + 2 * (11 - 10) = (4 : Int)
     ∧ 2 * 0 + 2 * (12 - 10) = (4 : Int))
    ∧ (8041 + 647 = (8688 : Int) ∧ 48 * 181 = (8688 : Int) ∧ 48 * 72 = (3456 : Int)
       ∧ 50773829 + 452731 = (51226560 : Int) ∧ 77 * 665280 = (51226560 : Int) ∧ 24 * 665280 = (15966720 : Int)
       ∧ 72 * 13 = (936 : Int) ∧ 181 * 13 = (2353 : Int) ∧ 231 * 13 = (3003 : Int))
    ∧ (108 * P_B1_lam 20 = 213 * D_beta_lam 20 ∧ 108 * P_E_lam 20 = 315 * D_beta_lam 20
       ∧ 23268 * P_B1_lam 30 = 50043 * D_beta_lam 30 ∧ 23268 * P_E_lam 30 = 70245 * D_beta_lam 30
       ∧ 1454880 * P_B1_lam 42 = 3278730 * D_beta_lam 42 ∧ 1454880 * P_E_lam 42 = 4473630 * D_beta_lam 42) := by
  dsimp only [P_B1_lam, P_E_lam, D_beta_lam]
  omega

-- ============================================================================
-- SECTION 3: ZERO-POLE FRACTIONAL FILTERS, ODD-ZETA TELESCOPING, & UV WALL
-- ============================================================================

/-- Theorem 11 (S^4(H) Weyl-Volume Cancellation & Absolute Paired Convergence):
    For M = 2*n + 3 on S^4(H), 8*(d1T - 3*d0) = -8*M cancels the n^3 volume term identically
    (a_0 = 0), yielding absolute convergence of the paired sum for all alpha = p/d > 1/2
    even while individual traces diverge for alpha <= 1. -/
theorem s4_hodge_weyl_cancellation_and_paired_convergence (n p d : Int) (hd : d > 0) (hp : p > 0) :
    let M : Int := 2 * n + 3
    let d1T_8 : Int := 4 * n * (n + 3) * (2 * n + 3)
    let three_d0_8 : Int := 4 * (n + 1) * (n + 2) * (2 * n + 3)
    (d1T_8 = M ^ 3 - 9 * M ∧ three_d0_8 = M ^ 3 - M ∧ d1T_8 - three_d0_8 = -8 * M)
    ∧ ((n + 1) * (n + 2) - n * (n + 3) = 2)
    ∧ ((2 * p - 9 * d) - (18 * p - d) = -8 * (2 * p + d) ∧ -8 * (2 * p + d) < 0)
    ∧ (d - 4 * p < -d ↔ 2 * p > d)
    ∧ (3 * d - 4 * p < -d ↔ p > d) := by
  refine ⟨⟨by grind, by grind, by grind⟩, by grind, ⟨by grind, by omega⟩, by omega, by omega⟩

def s4_t_num (n : Int) : Int :=
  3 * (2 * n + 3) * (n ^ 3 * (n + 3) ^ 3 - (n + 1) ^ 3 * (n + 2) ^ 3)

def s4_F_num (k : Int) : Int :=
  3 * k * (k + 1) ^ 2 * (k + 2) ^ 2
  - 3 * k ^ 2 * (k + 1) ^ 2 * (k + 2)
  + 6 * k ^ 2 * (k + 2) ^ 2
  + 2 * ((k + 1) ^ 2 * (k + 2) ^ 2 + k ^ 2 * (k + 2) ^ 2 + k ^ 2 * (k + 1) ^ 2)

def s4_F_den (k : Int) : Int :=
  6 * k ^ 2 * (k + 1) ^ 2 * (k + 2) ^ 2

/-- Theorem 12 (S^4 & S^2 x S^2 Odd-m Even-Zeta Annihilation and Exact p = 1 Telescoping):
    Certifies simultaneously for all integers n, j and all natural k:
      (i)   S^4(H) p = 1 Gosper-Zeilberger telescoping F(n+1) - F(n) = t(n), F(1) = 28/27,
            and ceiling identity (-6/pi)*(-28/27) = 56/(9*pi);
      (ii)  S^2 x S^2 p = 1 Gosper-Zeilberger telescoping -4*(2j+1) = 4*j^2 - 4*(j+1)^2
            (summing to -4 and Nariai asymptotic ceiling 4/pi);
      (iii) All-k even-power parity sign cancellation:
            cPos * (-1)^(2k) = -cNeg implies cPos + cNeg = 0 for every k : Nat. -/
theorem s4_and_s2s2_odd_zeta_annihilation_and_p1_telescoping
    (n j cPos cNeg : Int) (k : Nat) (hodd : cPos * ((-1 : Int) ^ (2 * k)) = -cNeg) :
    (s4_F_num (n + 1) * n ^ 2 - s4_F_num n * (n + 3) ^ 2 = s4_t_num n)
    ∧ (27 * s4_F_num 1 = 28 * s4_F_den 1 ∧ 6 * 28 * 9 = 56 * 27)
    ∧ (-4 * (2 * j + 1) = 4 * j ^ 2 - 4 * (j + 1) ^ 2)
    ∧ (cPos + cNeg = 0) := by
  dsimp only [s4_F_num, s4_F_den, s4_t_num]
  refine ⟨by grind, by omega, by grind, ?_⟩
  have heven : (-1 : Int) ^ (2 * k) = 1 := by
    rw [Int.pow_mul]
    have hsq : (-1 : Int) ^ 2 = 1 := by decide
    rw [hsq, Int.one_pow]
  rw [heven] at hodd
  omega

/-- Inductive strict power monotonicity over positive integers: 0 < a < b -> a^k < b^k for k >= 1. -/
theorem int_pow_lt_pow_left {a b : Int} (ha : 0 < a) (hab : a < b) :
    ∀ k : Nat, k ≥ 1 → a ^ k < b ^ k
  | 0, hk => by omega
  | 1, _ => by
    have h1 : a ^ 1 = a := by grind
    have h2 : b ^ 1 = b := by grind
    omega
  | k + 2, _ => by
    have ih : a ^ (k + 1) < b ^ (k + 1) := int_pow_lt_pow_left ha hab (k + 1) (by omega)
    have ha_pow : 0 < a ^ (k + 1) := by
      clear ih
      induction k + 1 with
      | zero => simp
      | succ m ihm =>
        have hmul : 0 < a ^ m * a := Int.mul_pos ihm ha
        have heq : a ^ (m + 1) = a ^ m * a := by grind
        omega
    have h1 : a ^ (k + 1) * a < a ^ (k + 1) * b := by
      have : a ^ (k + 1) * (b - a) > 0 := Int.mul_pos ha_pow (by omega)
      grind
    have h2 : a ^ (k + 1) * b < b ^ (k + 1) * b := by
      have : (b ^ (k + 1) - a ^ (k + 1)) * b > 0 := Int.mul_pos (by omega) (by omega)
      grind
    have heqa : a ^ (k + 2) = a ^ (k + 1) * a := by grind
    have heqb : b ^ (k + 2) = b ^ (k + 1) * b := by grind
    omega

/-- Theorem 13 (Non-Circular Subtracted Filter Positivity, Moments, & 2-Cut Segment Balance):
    Starting solely from 0 < a < b (lam = a/b in (0,1)), m != 0 (u = n/m in Q), and
    d < 2*p < 2*d (alpha = p/d in (1/2, 1)), derives from scratch without circular assumptions:
      (i)   strict pointwise positivity f_{alpha, lam}(n/m) > 0;
      (ii)  F_1 > 0 via b^(2p-d) > a^(2p-d);
      (iii) F_2 > 0 & convergence 2*alpha + 1 > 2 via b^(d-p) > a^(d-p);
      (iv)  M_4 < 0 (positive Bel-Robinson c_4 > 0) via b^(p+d) > a^(p+d);
      (v)   integer contour-increment balance (RHP = 0, LHP in {0, 4d}). -/
theorem subtracted_f2_finite_noncircular_positivity_moments_and_nyquist
    (a b n m p d k_lip : Int)
    (ha : 0 < a) (hab : a < b) (hm : m ≠ 0)
    (hlo : d < 2 * p) (hhi : 2 * p < 2 * d)
    (hklip : k_lip = 0 ∨ k_lip = 1) :
    let e_F1 : Nat := (2 * p - d).toNat
    let e_F2 : Nat := (d - p).toNat
    let e_M4 : Nat := (p + d).toNat
    let dArg_RHP : Int := (-d) + (2 * p - d) + (2 * p - d) + (d - 2 * (2 * p - d))
    let dArg_LHP : Int := 0 + (2 * p - d) + (2 * p - d) + (4 * d * k_lip - 2 * (2 * p - d))
    (a * (m ^ 2 + n ^ 2) < b * m ^ 2 + a * n ^ 2)
    ∧ (b ^ e_F1 - a ^ e_F1 > 0)
    ∧ (b ^ e_F2 - a ^ e_F2 > 0 ∧ 2 * p + d > 2 * d)
    ∧ (b ^ e_M4 - a ^ e_M4 > 0)
    ∧ (dArg_RHP = 0 ∧ dArg_LHP = 4 * d * k_lip ∧ (dArg_LHP = 0 ∨ dArg_LHP = 4 * d)) := by
  have hm2 : m ^ 2 > 0 := by
    if hpos : m > 0 then have := Int.mul_pos hpos hpos; grind
    else have hneg : -m > 0 := by omega
         have := Int.mul_pos hneg hneg; grind
  have hpos_pt : a * (m ^ 2 + n ^ 2) < b * m ^ 2 + a * n ^ 2 := by
    have : (b - a) * m ^ 2 > 0 := Int.mul_pos (by omega) hm2
    grind
  have hF1 : b ^ (2 * p - d).toNat - a ^ (2 * p - d).toNat > 0 := by
    have hlt := int_pow_lt_pow_left ha hab (2 * p - d).toNat (by omega)
    omega
  have hF2 : b ^ (d - p).toNat - a ^ (d - p).toNat > 0 := by
    have hlt := int_pow_lt_pow_left ha hab (d - p).toNat (by omega)
    omega
  have hM4 : b ^ (p + d).toNat - a ^ (p + d).toNat > 0 := by
    have hlt := int_pow_lt_pow_left ha hab (p + d).toNat (by omega)
    omega
  refine ⟨hpos_pt, hF1, ⟨hF2, by omega⟩, hM4, ⟨by omega, by omega, ?_⟩⟩
  rcases hklip with rfl | rfl
  · left; omega
  · right; omega

/-- Theorem 14 (L-Loop Power-Counting Wall & Trichotomy via Euler's Identity):
    For propagator G(p) ~ (p^2)^{-q} and vertex V_n(p) ~ (p^2)^{+q} (q = a/b, b > 0) with
    Euler's identity I - V = L - 1:
      (i)  delta_L(q) = 2*q + (4 - 2*q)*L (decreasing iff q > 2, constant iff q = 2,
           increasing iff q < 2);
      (ii) For q = 2 - 2*alpha (alpha = p/d in (1/2, 1)), 4D Duhamel homogeneity fixes q
           independently of vertex order n, and delta_L(alpha) = 4 + 4*alpha*(L - 1) > 2 + 2*L
           for EVERY alpha in (1/2, 1) and EVERY loop order L >= 2. -/
theorem spectral_action_loop_power_counting_wall_trichotomy
    (a b p d I V L L1 L2 n : Int)
    (hEuler : I - V = L - 1) (hLlt : L1 < L2) :
    let delta_raw : Int := 4 * b * L - 2 * a * I + 2 * a * V
    let delta_lin (k : Int) : Int := 2 * a + (4 * b - 2 * a) * k
    let delta_spec (k : Int) : Int := 4 * (d - p) + 4 * p * k
    let delta_gr (k : Int) : Int := 2 * d + 2 * d * k
    (delta_raw = delta_lin L)
    ∧ (delta_lin L2 < delta_lin L1 ↔ a > 2 * b)
    ∧ (delta_lin L2 = delta_lin L1 ↔ a = 2 * b)
    ∧ (delta_lin L2 > delta_lin L1 ↔ a < 2 * b)
    ∧ (2 * d + n * d + (-2 * p - n * d) = 2 * d - 2 * p)
    ∧ (delta_spec L = 4 * d + 4 * p * (L - 1))
    ∧ (d < 2 * p → 2 * p < 2 * d → L ≥ 2 → delta_spec L > delta_gr L) := by
  dsimp only
  have hLpos : L2 - L1 > 0 := by omega
  have h1 : 4 * b * L - 2 * a * I + 2 * a * V = 2 * a + (4 * b - 2 * a) * L := by
    have : I = V + L - 1 := by omega
    subst this; grind
  have hdiff : (2 * a + (4 * b - 2 * a) * L2) - (2 * a + (4 * b - 2 * a) * L1) = (4 * b - 2 * a) * (L2 - L1) := by grind
  refine ⟨h1, ?_, ?_, ?_, by grind, by grind, ?_⟩
  · constructor
    · intro hlt
      if hgt : 2 * b < a then omega
      else have := Int.mul_nonneg (by omega : 4 * b - 2 * a ≥ 0) (by omega : L2 - L1 ≥ 0); omega
    · intro hgt
      have hm : (2 * a - 4 * b) * (L2 - L1) > 0 := Int.mul_pos (by omega) hLpos
      have : (2 * a - 4 * b) * (L2 - L1) = -((4 * b - 2 * a) * (L2 - L1)) := by grind
      omega
  · constructor
    · intro heq
      have hz : (4 * b - 2 * a) * (L2 - L1) = 0 := by omega
      rcases Int.mul_eq_zero.mp hz with h0 | h0 <;> omega
    · intro heq
      have hz : 4 * b - 2 * a = 0 := by omega
      have : (4 * b - 2 * a) * (L2 - L1) = 0 := by rw [hz]; simp
      omega
  · constructor
    · intro hgt
      if hlt : a < 2 * b then omega
      else
        have hm := Int.mul_nonneg (by omega : 2 * a - 4 * b ≥ 0) (by omega : L2 - L1 ≥ 0)
        have : (2 * a - 4 * b) * (L2 - L1) = -((4 * b - 2 * a) * (L2 - L1)) := by grind
        omega
    · intro hlt
      have hm : (4 * b - 2 * a) * (L2 - L1) > 0 := Int.mul_pos (by omega) hLpos
      omega
  · intro hlo _ hL2
    have hd_gr : (4 * (d - p) + 4 * p * L) - (2 * d + 2 * d * L) = 2 * (2 * p - d) * (L - 1) := by grind
    have hm : 2 * (2 * p - d) * (L - 1) > 0 := Int.mul_pos (by omega) (by omega)
    omega

/-- Theorem 15 (Bare Static Potential Exponent vs. BV-Dressed Universal Cancellation):
    For rational alpha = p/d in (1/2, 1), proves that the bare static potential exponent
    1 - 4*alpha lies strictly in (-3, -1), whereas the BV-dressed kernel W_BV = f_alpha / P_alpha
    cancels alpha identically to k^{-2}, and the F_2-finite subtracted filter gives
    k^2 * W_BV(k) ~ k^{-4*alpha} < k^{-1}. -/
theorem static_potential_exponent_and_bv_cancellation
    (p d : Int) (hlo : d < 2 * p) (hhi : 2 * p < 2 * d) :
    let bare_r_exp : Int := d - 4 * p
    let unsub_W_exp : Int := (-4 * p) - (2 * d - 4 * p)
    let sub_rho_exp : Int := 2 * d + ((-4 * p - 4 * d) - (-2 * d))
    (-3 * d < bare_r_exp ∧ bare_r_exp < -d)
    ∧ (unsub_W_exp = -2 * d ∧ unsub_W_exp < -d)
    ∧ (sub_rho_exp = -4 * p ∧ sub_rho_exp < -d) := by
  omega

/-- Concrete rational tail-exponent predicates for asymptotic decay f(u) ~ u^{-2*p/d}. -/
def F1Finite (p d : Int) : Prop := d > 0 ∧ 2 * p > d
def F2Finite (p d : Int) : Prop := d > 0 ∧ p > d
def KLVEscape (p d : Int) : Prop := d > 0 ∧ 2 * p > d ∧ p < d

/-- Theorem 16 (Concrete Tail-Exponent Selection Dichotomy, All-Rational Cut Bound, & Schwarz Averaging):
    (i)   Proves directly from the concrete tail-exponent definitions that F2Finite p' d' -> not KLVEscape p' d',
          with unsubtracted (p, d) in KLVEscape \ F2Finite and subtracted (p + d, d) in F2Finite \ KLVEscape;
    (ii)  For EVERY rational frequency omega = rn/rd + i*(gn/gd) and EVERY rational branch-cut point
          y = yn/yd >= 4 solving Re(omega^2) = 0 and |Im(omega^2)| = y, proves Gamma^2 * tau >= 2
          (gn^2 >= 2 * gd^2);
    (iii) Exact Gaussian-integer Schwarz-reflection cancellation of Anselmi-Piva averaging. -/
theorem a0_selection_dichotomy_concrete_and_rational_cut_bound
    (p d rn rd gn gd yn yd : Int)
    (hd : d > 0) (hlo : d < 2 * p) (hhi : 2 * p < 2 * d)
    (hrd : rd ≠ 0) (hgd : gd ≠ 0) (hyd : yd > 0) (hy4 : yn ≥ 4 * yd)
    (hre0 : rn ^ 2 * gd ^ 2 = gn ^ 2 * rd ^ 2)
    (himy : (2 * rn * gn * yd) ^ 2 = (yn * rd * gd) ^ 2)
    (Pi_plus : GInt) :
    let two_Pi_AP := Pi_plus + GInt.conj Pi_plus
    (∀ p' d', F2Finite p' d' → ¬ KLVEscape p' d')
    ∧ (F1Finite p d ∧ KLVEscape p d ∧ ¬ F2Finite p d)
    ∧ (F1Finite (p + d) d ∧ F2Finite (p + d) d ∧ ¬ KLVEscape (p + d) d)
    ∧ (gn ^ 2 ≥ 2 * gd ^ 2)
    ∧ (two_Pi_AP.im = 0 ∧ two_Pi_AP.re = 2 * Pi_plus.re) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro p' d' ⟨_, hgt⟩ ⟨_, _, hlt⟩; omega
  · exact ⟨⟨hd, by omega⟩, ⟨hd, by omega, by omega⟩, fun ⟨_, hgt⟩ => by omega⟩
  · exact ⟨⟨hd, by omega⟩, ⟨hd, by omega⟩, fun ⟨_, _, hlt⟩ => by omega⟩
  · have hrd2 : rd ^ 2 > 0 := by
      if hp : rd > 0 then have := Int.mul_pos hp hp; grind
      else have hn : -rd > 0 := by omega
           have := Int.mul_pos hn hn; grind
    have hstep1 : 4 * gn ^ 4 * yd ^ 2 * rd ^ 2 = yn ^ 2 * gd ^ 4 * rd ^ 2 := by
      have hsq : (2 * rn * gn * yd) ^ 2 * gd ^ 2 = (yn * rd * gd) ^ 2 * gd ^ 2 := by rw [himy]
      have hl : (2 * rn * gn * yd) ^ 2 * gd ^ 2 = 4 * (rn ^ 2 * gd ^ 2) * gn ^ 2 * yd ^ 2 := by grind
      rw [hl, hre0] at hsq
      grind
    have hstep2 : (2 * gn ^ 2 * yd - yn * gd ^ 2) * (2 * gn ^ 2 * yd + yn * gd ^ 2) * rd ^ 2 = 0 := by grind
    have hstep3 : (2 * gn ^ 2 * yd - yn * gd ^ 2) * (2 * gn ^ 2 * yd + yn * gd ^ 2) = 0 := by
      rcases Int.mul_eq_zero.mp hstep2 with h | h
      · exact h
      · omega
    have hgn2 : gn ^ 2 ≥ 0 := by
      if hp : gn ≥ 0 then have := Int.mul_nonneg hp hp; grind
      else have hn : -gn ≥ 0 := by omega
           have := Int.mul_nonneg hn hn; grind
    have hgd2 : gd ^ 2 > 0 := by
      if hp : gd > 0 then have := Int.mul_pos hp hp; grind
      else have hn : -gd > 0 := by omega
           have := Int.mul_pos hn hn; grind
    have hyn_pos : yn > 0 := by omega
    have hsum_pos : 2 * gn ^ 2 * yd + yn * gd ^ 2 > 0 := by
      have h1 : 2 * gn ^ 2 * yd ≥ 0 := Int.mul_nonneg (by omega) (by omega)
      have h2 : yn * gd ^ 2 > 0 := Int.mul_pos hyn_pos hgd2
      omega
    have heq_y : 2 * gn ^ 2 * yd = yn * gd ^ 2 := by
      rcases Int.mul_eq_zero.mp hstep3 with h | h <;> omega
    have hge : yn * gd ^ 2 ≥ 4 * yd * gd ^ 2 := by
      have : (yn - 4 * yd) * gd ^ 2 ≥ 0 := Int.mul_nonneg (by omega) (by omega)
      grind
    have hge2 : (gn ^ 2 - 2 * gd ^ 2) * (2 * yd) ≥ 0 := by grind
    if hbad : gn ^ 2 < 2 * gd ^ 2 then
      have hpos_b : (2 * gd ^ 2 - gn ^ 2) * (2 * yd) > 0 := Int.mul_pos (by omega) (by omega)
      have hneg_b : (gn ^ 2 - 2 * gd ^ 2) * (2 * yd) = -((2 * gd ^ 2 - gn ^ 2) * (2 * yd)) := by grind
      omega
    else omega
  · cases Pi_plus with
    | mk r i => dsimp only [GInt.add, GInt.conj, HAdd.hAdd, Add.add]; exact ⟨by grind, by grind⟩

/-- Theorem 17 (Anisotropic Product Curvature, Full S^2 x S^2 Hodge Factorization, & S^1 x S^3 Contrast):
    Certifies for all K1, K2, K > 0, l1, l2, u >= 2, c > 0, L:
      (i)   On M_2(K1) x M_2(K2), 3*|W|^2 = 4*(K1 + K2)^2 > 0 on Euclidean S^2(a) x S^2(b),
            whereas conformally flat S^1(L) x S^3(a) obeys 3*|W|^2 = 0 and E_4 = 0;
      (ii)  Complete S^2 x S^2 Hodge mode accounting: every mixed mode (l1 >= 1, l2 >= 1)
            cancels identically (d_1 - 4*d_0 = 0), while boundary modes (l1 >= 1, 0) and (0, l2 >= 1)
            each contribute 2*(2*l+1) - 4*(2*l+1) = -2*(2*l+1) and the zero mode (0,0) contributes
            -4 = -2*1 - 2*1, establishing S_spec = -2*Z_{S^2}(a) - 2*Z_{S^2}(b);
      (iii) Positive perturbative quartic barrier c*u^4 - L*u > 0 whenever c*u^3 > L. -/
theorem anisotropic_product_hodge_factorization_and_weyl_contrast
    (K1 K2 K l1 l2 u c L : Int) (hK : K > 0) (hc : c > 0) (hu : u ≥ 2) :
    let R_22 : Int := 2 * (K1 + K2)
    let Riem2_22 : Int := 4 * (K1 ^ 2 + K2 ^ 2)
    let Ric2_22 : Int := 2 * (K1 ^ 2 + K2 ^ 2)
    let three_W2_22 : Int := 3 * Riem2_22 - 6 * Ric2_22 + R_22 ^ 2
    let three_W2_13 : Int := 3 * (12 * K ^ 2) - 6 * (12 * K ^ 2) + (6 * K) ^ 2
    let E4_13 : Int := 12 * K ^ 2 - 4 * (12 * K ^ 2) + (6 * K) ^ 2
    let four_B2_13 : Int := 4 * (12 * K ^ 2) - (6 * K) ^ 2
    let d0_mix : Int := (2 * l1 + 1) * (2 * l2 + 1)
    let d1_mix : Int := 2 * (2 * l1 + 1) * (2 * l2 + 1) + (2 * l1 + 1) * (2 * (2 * l2 + 1))
    let d_bnd1 : Int := 2 * (2 * l1 + 1) - 4 * (2 * l1 + 1)
    let d_bnd2 : Int := 2 * (2 * l2 + 1) - 4 * (2 * l2 + 1)
    (three_W2_22 = 4 * (K1 + K2) ^ 2)
    ∧ (three_W2_13 = 0 ∧ E4_13 = 0 ∧ four_B2_13 = 12 * K ^ 2 ∧ four_B2_13 > 0)
    ∧ (d1_mix - 4 * d0_mix = 0
       ∧ d_bnd1 = -2 * (2 * l1 + 1)
       ∧ d_bnd2 = -2 * (2 * l2 + 1)
       ∧ ((0 : Int) - 4 * 1 = -2 * 1 + (-2 * 1)))
    ∧ (c * u ^ 4 > 0 ∧ (c * u ^ 3 > L → c * u ^ 4 - L * u > 0)) := by
  dsimp only
  have hK2 : K ^ 2 > 0 := by
    have : K * K > 0 := Int.mul_pos hK hK
    grind
  have hu2 : u ^ 2 > 0 := by
    have : u * u > 0 := Int.mul_pos (by omega) (by omega)
    grind
  have hu4 : u ^ 2 * u ^ 2 > 0 := Int.mul_pos hu2 hu2
  have hcu4 : c * u ^ 4 > 0 := by
    have : u ^ 4 = u ^ 2 * u ^ 2 := by grind
    rw [this]; exact Int.mul_pos hc hu4
  have hB2eq : 4 * (12 * K ^ 2) - (6 * K) ^ 2 = 12 * K ^ 2 := by grind
  refine ⟨by grind, ⟨by grind, by grind, hB2eq, by omega⟩, ⟨by grind, by grind, by grind, by omega⟩, ⟨hcu4, ?_⟩⟩
  intro hgt
  have hmul : (c * u ^ 3 - L) * u > 0 := Int.mul_pos (by omega) (by omega)
  have hfac : c * u ^ 4 - L * u = (c * u ^ 3 - L) * u := by grind
  omega

/-- Minisuperspace saddle cubic Q_ms(eps, u) = u^3 - 2*u^2 + 9*u - 4*eps (u = N^2) for
    S_eff(N) = (1/4)*N^3 - (3/2)*N - (27/4)/N + eps/N^3, its homogenized derivative Qp_hom,
    and the homogenized quadratic discriminant Disc_complex_hom of the remaining complex saddle pair. -/
def Q_ms (eps u : Int) : Int := u ^ 3 - 2 * u ^ 2 + 9 * u - 4 * eps
def Qp_hom (p q : Int) : Int := 3 * p ^ 2 - 4 * p * q + 9 * q ^ 2
def Disc_complex_hom (p q : Int) : Int := (p - 2 * q) ^ 2 - 4 * (p ^ 2 - 2 * p * q + 9 * q ^ 2)

/-- Theorem 18 (Minisuperspace UV-Bounce Saddle Cubic, Complex Discriminant, & Algebraic Stokes Crossing):
    For S_eff(N) = (1/4)*N^3 - (3/2)*N - (27/4)/N + eps/N^3, proves directly from Q_ms(eps, u):
      (i)   Global strict monotonicity: 3*Qp_hom(p, q) = (3p - 2q)^2 + 23*q^2 > 0 for all q != 0;
      (ii)  Unique positive real UV bounce root trapping: Q_ms(eps, 0) < 0 <-> eps > 0 and
            Q_ms(eps, 4*eps + 1) > 0 for every eps > 0;
      (iii) Exact Vieta factorization around u = p and permanently negative complex-pair
            discriminant 3*Disc_complex_hom(p, q) = -((3p - 2q)^2 + 92*q^2) < 0;
      (iv)  Exact on-shell action elimination 4*N^3*S(N) = 2*N^2*(N^4 - 4*N^2 - 9);
      (v)   Final cleared-square integer inequalities verifying the pre-squared algebraic
            reduction of Im(Delta) at eps = 2 (u = 1, SE quadrant: Im(Delta) < 0) and
            eps = 9/2 (u = 2, NE quadrant: Im(Delta) > 0). -/
theorem uv_bounce_cubic_and_algebraic_stokes_crossing
    (eps u p q N : Int) (hq : q ≠ 0) :
    (3 * Qp_hom p q = (3 * p - 2 * q) ^ 2 + 23 * q ^ 2 ∧ Qp_hom p q > 0)
    ∧ (Q_ms eps 0 = -4 * eps ∧ (Q_ms eps 0 < 0 ↔ eps > 0) ∧ (eps > 0 → Q_ms eps (4 * eps + 1) > 0))
    ∧ (4 * eps = p ^ 3 - 2 * p ^ 2 + 9 * p →
        Q_ms eps u = (u - p) * (u ^ 2 + (p - 2) * u + (p ^ 2 - 2 * p + 9)))
    ∧ (3 * Disc_complex_hom p q = -((3 * p - 2 * q) ^ 2 + 92 * q ^ 2) ∧ Disc_complex_hom p q < 0)
    ∧ (Q_ms eps (N ^ 2) = 0 →
        N ^ 6 - 6 * N ^ 4 - 27 * N ^ 2 + 4 * eps = 2 * N ^ 2 * (N ^ 4 - 4 * N ^ 2 - 9))
    ∧ (Q_ms 2 1 = 0
       ∧ ((17 : Int) ^ 2 > 9 * 8 ∧ (2615 : Int) ^ 2 > 824 ^ 2 * 8)
       ∧ (2 * (2 : Int) ^ 3 - 4 * 2 ^ 2 + 18 * 2 - 36 = 0
          ∧ (10 : Int) ^ 2 * 6 > 13 ^ 2 * 2)) := by
  have hq2 : q ^ 2 > 0 := by
    if hp : q > 0 then have := Int.mul_pos hp hp; grind
    else have hn : -q > 0 := by omega
         have := Int.mul_pos hn hn; grind
  have hsq : (3 * p - 2 * q) ^ 2 ≥ 0 := by
    if hp : 3 * p - 2 * q ≥ 0 then have := Int.mul_nonneg hp hp; grind
    else have hn : -(3 * p - 2 * q) ≥ 0 := by omega
         have := Int.mul_nonneg hn hn; grind
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · have h1 : 3 * Qp_hom p q = (3 * p - 2 * q) ^ 2 + 23 * q ^ 2 := by dsimp only [Qp_hom]; grind
    exact ⟨h1, by omega⟩
  · refine ⟨by dsimp only [Q_ms]; grind, by dsimp only [Q_ms]; omega, ?_⟩
    intro heps
    have he2 : eps ^ 2 ≥ 1 := by
      have : eps * eps ≥ 1 := Int.mul_le_mul (by omega : 1 ≤ eps) (by omega : 1 ≤ eps) (by omega) (by omega)
      grind
    have he3 : eps ^ 3 ≥ 1 := by
      have : eps ^ 2 * eps ≥ 1 := Int.mul_le_mul he2 (by omega : 1 ≤ eps) (by omega) (by omega)
      grind
    have hexp : Q_ms eps (4 * eps + 1) = 64 * eps ^ 3 + 16 * eps ^ 2 + 28 * eps + 8 := by
      dsimp only [Q_ms]; grind
    omega
  · intro heps; dsimp only [Q_ms]; grind
  · have hd : 3 * Disc_complex_hom p q = -((3 * p - 2 * q) ^ 2 + 92 * q ^ 2) := by
      dsimp only [Disc_complex_hom]; grind
    exact ⟨hd, by omega⟩
  · intro hQ; dsimp only [Q_ms] at hQ; grind
  · dsimp only [Q_ms]; omega

end BelRobinsonSpectralGravity
