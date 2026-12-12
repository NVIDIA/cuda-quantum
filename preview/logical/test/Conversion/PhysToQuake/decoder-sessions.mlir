// ========================================================================== //
// Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        //
// All rights reserved.                                                       //
//                                                                            //
// This source code and the accompanying materials are made available under   //
// the terms of the Apache License 2.0 which accompanies this distribution.   //
// ========================================================================== //

// REQUIRES: qlx-opt, cudaq-quake
// RUN: qlx-opt --pass-pipeline='builtin.module(phys-resolve-decoder-sessions{entry=entry},phys-resolve-decoder-sessions{entry=entry})' %s | FileCheck %s

// Reserve @fixed's explicit ID even though its first use follows @left and
// @right. A second pass must preserve the assignments in the selected entry.
phys.machine @m {
  phys.resource_class @q {count = 1 : i64, kind = "qubit", native_actions = []}
}
phys.graph @entry on @m : (i1) -> () {
^bb0(%bit: i1):
  phys.submit_syndrome %bit {round = 0 : i64, decoder = @left, event_id = "first"} : i1
  phys.submit_syndrome %bit {round = 0 : i64, decoder = @right, event_id = "second"} : i1
  phys.submit_syndrome %bit {round = 0 : i64, decoder = @fixed, decoder_session = 0 : i64, event_id = "fixed"} : i1
  %r = phys.decode_bit %bit {decoder = @left, event_id = "read"} : i1 -> i1
  phys.return
}
// CHECK-LABEL: phys.graph @entry
// CHECK: decoder = @left, decoder_session = 1 : i64
// CHECK: decoder = @right, decoder_session = 2 : i64
// CHECK: decoder = @fixed, decoder_session = 0 : i64
// CHECK: decoder = @left, decoder_session = 1 : i64

phys.graph @unused on @m : (i1) -> () {
^bb0(%bit: i1):
  phys.submit_syndrome %bit {round = 0 : i64, decoder = @unused, event_id = "unused"} : i1
  phys.return
}
// CHECK-LABEL: phys.graph @unused
// CHECK: {decoder = @unused, event_id = "unused", round = 0 : i64}
