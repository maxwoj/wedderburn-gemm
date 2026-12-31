/-
  wedderburn-gemm — Automated Axiom Audit (bigospeedrun 3-layer blueprint)
  Prints axioms for every certified theorem; verified by tools/verify_lean_certs.sh.
-/
import WedderburnCerts

#print axioms WedderburnCerts.gauss_3m_exact
#print axioms WedderburnCerts.howell_lafon_8m_exact
#print axioms WedderburnCerts.quaternion_associative_exact
#print axioms WedderburnCerts.octonion_32m_exact
#print axioms WedderburnCerts.octonion_non_associative_witness
#print axioms WedderburnCerts.octonion_basis_alternative_exact
#print axioms WedderburnCerts.bcs_cyclic_transpose_dA
#print axioms WedderburnCerts.bcs_cyclic_transpose_dB
