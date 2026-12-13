"""The program that runs the dog noisy-map policy on Testudog (docs/onboard_program_plan.md).

Runs on the robot, numpy only: ``contract``, ``policy``, ``attitude``, ``observation``,
``robot_io``, ``controller``; on the robot also ``ak60``, ``hardware`` (+ ``hardware.json``), ``can_robot``
(python-can) and the bench tool ``check_phase1``. Tests only: ``fake_can``. Development only, on the Mac: ``export_bundle``, ``record_trace``
(mjlab), ``sim_robot``, ``check_phase0`` (MuJoCo).
"""
