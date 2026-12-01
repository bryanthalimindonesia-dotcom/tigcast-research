import Init

namespace Tigcast

/--
For a 24-shirt order at Rp100,000 per shirt and Rp150,000 received per sale,
n / d denotes expected units sold. A positive denominator allows revenue
and cost to be compared after multiplication by d. This benchmark assumes
zero opening stock, no value for leftovers and no other charges.
-/
theorem batch24_positive_iff (n d : Nat) (_hd : 0 < d) :
    100000 * 24 * d < 150000 * n ↔ 16 * d < n := by
  omega

/-- A sale expectation of exactly 16 shirts makes the two order values tie. -/
theorem batch24_break_even_iff (n d : Nat) (_hd : 0 < d) :
    150000 * n = 100000 * 24 * d ↔ n = 16 * d := by
  omega

#print axioms batch24_positive_iff
#print axioms batch24_break_even_iff

end Tigcast
