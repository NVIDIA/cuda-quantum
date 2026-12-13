// ========================================================================== //
// Copyright (c) 2026 NVIDIA Corporation & Affiliates.                        //
// All rights reserved.                                                       //
//                                                                            //
// This source code and the accompanying materials are made available under   //
// the terms of the Apache License 2.0 which accompanies this distribution.   //
// ========================================================================== //

// RUN: qlx-opt %s --phys-schedule='graph=entry result=schedule' | qlx-opt | FileCheck %s

// The extra X delays @s's syndrome input past the terminal measurement.
// Its readout must still wait for round0. The other decoder can receive
// its measurement as soon as it is available.
phys.machine @m {
  phys.resource_class @qubits {count = 2 : i64, kind = "qubit", native_actions = [@x], native_instruments = [@mz]}
}
phys.action @x {arity = 1 : i64, process = "{\"kind\":\"builtin\",\"name\":\"x\"}"}
phys.instrument @mz {arity = 1 : i64, kind = "measure", process = "{\"kind\":\"builtin\",\"name\":\"measure_z\"}", record_schema = "bit"}
phys.resource @q {index = 0 : i64, kind = "qubit", resource_class = @qubits}
phys.resource @b {index = 1 : i64, kind = "qubit", resource_class = @qubits}
phys.graph @entry on @m : () -> i1 {
  %q = phys.acquire [@q] {event_id = "acquire"} : !phys.state<@q>
  %qx = phys.apply @x(%q) {event_id = "delay_by_x"} : (!phys.state<@q>) -> !phys.state<@q>
  %m = phys.measure @mz(%qx) {destructive, event_id = "read", record_id = "out"} : (!phys.state<@q>) -> !phys.record<@bit>
  %qb = phys.acquire [@b] {event_id = "acq_b"} : !phys.state<@b>
  %n = phys.measure @mz(%qb) {destructive, event_id = "read_b", record_id = "out_b"} : (!phys.state<@b>) -> !phys.record<@bit>
  phys.submit_syndrome %m {decoder = @s, round = 0 : i64, event_id = "round0"} : !phys.record<@bit>
  phys.submit_syndrome %n {decoder = @other, round = 0 : i64, event_id = "independent"} : !phys.record<@bit>
  %r = phys.decode_bit %n {decoder = @s, event_id = "terminal"} : !phys.record<@bit> -> i1
  phys.return %r : i1
}
// The terminal measurement is ready first. Its readout must wait for the
// earlier submission on @s. The submission on @other can start immediately.
// CHECK: phys.schedule @schedule
// CHECK-SAME: "round0|submit_syndrome|2|1|decoder:s|
// CHECK-SAME: "independent|submit_syndrome|1|1|decoder:other|
// CHECK-SAME: "terminal|decode_bit|3|1|decoder:s|
// CHECK-SAME: resource_deps=round0|
