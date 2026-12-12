// ========================================================================== //
// Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        //
// All rights reserved.                                                       //
//                                                                            //
// This source code and the accompanying materials are made available under   //
// the terms of the Apache License 2.0 which accompanies this distribution.   //
// ========================================================================== //

// REQUIRES: qlx-opt, cudaq-quake
// RUN: qlx-opt --split-input-file --phys-resolve-decoder-sessions=entry=entry --verify-diagnostics %s

// Distinct decoder names require distinct runtime IDs. All uses of a named
// decoder must agree on its explicit ID and number of observables.

phys.machine @m {
  phys.resource_class @q {count = 1 : i64, kind = "qubit", native_actions = []}
}
phys.graph @entry on @m : (i1) -> () {
^bb0(%bit: i1):
  phys.submit_syndrome %bit {round = 0 : i64, decoder = @s, decoder_session = 4 : i64, event_id = "first"} : i1
  // expected-error@+1 {{runtime ID 4 is shared by distinct decoder names}}
  %r = phys.decode_bit %bit {decoder = @t, decoder_session = 4 : i64, event_id = "second"} : i1 -> i1
  phys.return
}

// -----

phys.machine @m {
  phys.resource_class @q {count = 1 : i64, kind = "qubit", native_actions = []}
}
phys.graph @entry on @m : (i1) -> () {
^bb0(%bit: i1):
  phys.submit_syndrome %bit {round = 0 : i64, decoder = @s, decoder_session = 4 : i64, event_id = "first"} : i1
  // expected-error@+1 {{conflicting runtime IDs for decoder @s}}
  %r = phys.decode_bit %bit {decoder = @s, decoder_session = 5 : i64, event_id = "second"} : i1 -> i1
  phys.return
}

// -----

phys.machine @m {
  phys.resource_class @q {count = 1 : i64, kind = "qubit", native_actions = []}
}
phys.graph @entry on @m : (i1) -> () {
^bb0(%bit: i1):
  phys.submit_syndrome %bit {round = 0 : i64, decoder = @s, event_id = "first"} : i1
  // expected-error@+1 {{inconsistent observable count for decoder}}
  %r = phys.decode_bit %bit {decoder = @s, decoder_num_observables = 3 : i64, event_id = "second"} : i1 -> i1
  phys.return
}
