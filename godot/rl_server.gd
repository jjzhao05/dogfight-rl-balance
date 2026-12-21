extends SceneTree
## RL bridge for DogFight Engineer. Runs headless inside the game project and
## talks to Python over a local TCP socket with line-delimited JSON.
##
##   godot --headless --path <game> --script <this file> -- --port=<n>
##
## Python listens, Godot connects. Commands (one JSON object per line):
##   {"cmd":"reset", "seed":1, "a":"res://data/builds/viper_phase1.json",
##    "b":"res://data/builds/eagle_baseline.json", "opponent":"scripted"|"none",
##    "decision_ticks":30, "max_time":240}
##   {"cmd":"step", "action":[8 floats in -1..1]}
##   {"cmd":"close"}
## Every reply is one JSON line: {"obs":[...], "reward":r, "done":bool, "info":{}}.
##
## Side A (team 0) is flown by the agent through Combatant.external_control.
## Side B is the game's scripted tactical AI ("scripted") or flies straight ("none").

const OBS_SIZE := 28
const ACTION_SIZE := 8

var _peer := StreamPeerTCP.new()
var _buf := ""
var _reg: DataRegistry
var _sim: CombatSim
var _me: Combatant
var _foe: Combatant
var _pilot: RLPilot
var _decision_ticks := 30
var _max_time := 240.0
var _prev_my_int := 1.0
var _prev_foe_int := 1.0


class RLPilot extends RefCounted:
	var controls := AircraftControls.new()

	func controls_for(_c: Combatant, _sim: CombatSim, _dt: float) -> AircraftControls:
		return controls

	## Action vector (each -1..1) to flight-model requests. v0 mapping; the
	## all-zero action is straight-and-level at half throttle, no weapons.
	func set_action(a: Array) -> void:
		var ctl := AircraftControls.new()
		ctl.bank_cmd = clampf(float(a[0]), -1.0, 1.0) * 2.4
		var n := clampf(float(a[1]), -1.0, 1.0)
		ctl.n_cmd = 1.0 + 8.0 * n if n >= 0.0 else 1.0 + 2.0 * n
		ctl.throttle_cmd = (clampf(float(a[2]), -1.0, 1.0) + 1.0) * 0.5
		ctl.ab_cmd = 1.0 if float(a[3]) > 0.0 else 0.0
		ctl.speedbrake_cmd = (clampf(float(a[4]), -1.0, 1.0) + 1.0) * 0.5
		ctl.trigger = float(a[5]) > 0.0
		ctl.fire_munition = float(a[6]) > 0.0
		ctl.flare = float(a[7]) > 0.0
		controls = ctl


func _initialize() -> void:
	var port := 0
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--port="):
			port = int(arg.get_slice("=", 1))
	if port == 0:
		printerr("rl_server: --port=<n> is required")
		quit(2)
		return
	_reg = DataRegistry.new()
	if not _reg.load_all():
		for e in _reg.errors:
			printerr(e)
		quit(2)
		return
	if _peer.connect_to_host("127.0.0.1", port) != OK:
		printerr("rl_server: cannot connect to 127.0.0.1:%d" % port)
		quit(3)
		return
	while true:
		_peer.poll()
		var st := _peer.get_status()
		if st == StreamPeerTCP.STATUS_CONNECTED:
			break
		if st == StreamPeerTCP.STATUS_ERROR or st == StreamPeerTCP.STATUS_NONE:
			printerr("rl_server: connection failed")
			quit(3)
			return
		OS.delay_msec(1)
	_serve()


func _serve() -> void:
	while true:
		var line := _read_line()
		if line == "":
			break
		var msg = JSON.parse_string(line)
		if typeof(msg) != TYPE_DICTIONARY:
			_send({"error": "bad json"})
			continue
		var cmd := str(msg.get("cmd", ""))
		if cmd == "reset":
			_send(_reset(msg))
		elif cmd == "step":
			_send(_step(msg.get("action", [])))
		elif cmd == "close":
			break
		else:
			_send({"error": "unknown cmd: " + cmd})
	if _sim != null:
		_sim.dispose()
	_peer.disconnect_from_host()
	quit(0)


func _read_line() -> String:
	while true:
		var nl := _buf.find("\n")
		if nl >= 0:
			var line := _buf.substr(0, nl)
			_buf = _buf.substr(nl + 1)
			return line
		_peer.poll()
		if _peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
			return ""
		var n := _peer.get_available_bytes()
		if n > 0:
			_buf += _peer.get_utf8_string(n)
		else:
			OS.delay_usec(20)
	return ""


func _send(d: Dictionary) -> void:
	_peer.put_data((JSON.stringify(d) + "\n").to_utf8_buffer())


func _reset(msg: Dictionary) -> Dictionary:
	if _sim != null:
		_sim.dispose()
	_decision_ticks = int(msg.get("decision_ticks", 30))
	_max_time = float(msg.get("max_time", 240.0))
	var a := _reg.load_build(str(msg.get("a", "res://data/builds/viper_phase1.json")))
	var b := _reg.load_build(str(msg.get("b", "res://data/builds/eagle_baseline.json")))
	var overrides := {"ai_a": -1, "ai_b": -1}
	for k in msg.get("sim_overrides", {}):
		overrides[k] = msg["sim_overrides"][k]
	_sim = CombatSim.one_v_one(_reg, a, b, int(msg.get("seed", 1)), overrides)
	_me = _sim.combatants[0]
	_foe = _sim.combatants[1]
	_pilot = RLPilot.new()
	_me.external_control = _pilot
	if str(msg.get("opponent", "scripted")) == "none":
		_foe.ai_enabled = false
	_prev_my_int = _me.state.integrity
	_prev_foe_int = _foe.state.integrity
	return {"obs": _obs(), "reward": 0.0, "done": false, "info": {}}


func _step(action: Array) -> Dictionary:
	if _sim == null:
		return {"error": "step before reset"}
	if action.size() != ACTION_SIZE:
		return {"error": "action must have %d values" % ACTION_SIZE}
	_pilot.set_action(action)
	var n := 0
	while n < _decision_ticks and not _sim.finished and _sim.time < _max_time:
		_sim.step()
		n += 1
	var my_int := _me.state.integrity
	var foe_int := _foe.state.integrity
	# Shaping: integrity taken from the foe minus integrity lost.
	var reward := (_prev_foe_int - foe_int) - (_prev_my_int - my_int)
	_prev_my_int = my_int
	_prev_foe_int = foe_int
	var done := _sim.finished or _sim.time >= _max_time
	var info := {"time": _sim.time}
	if done:
		var winner := -1
		if _sim.finished:
			winner = int(_sim.result.get("winner_team", -1))
		if winner == 0:
			reward += 1.0
		elif winner == 1:
			reward -= 1.0
		info["winner"] = winner
		info["reason"] = str(_sim.result.get("reason", "max_time"))
		info["my_integrity"] = my_int
		info["foe_integrity"] = foe_int
	return {"obs": _obs(), "reward": reward, "done": done, "info": info}


## Ego-centric observation (28 floats). Frame: x right, y up (lift direction),
## z forward (velocity), built from the velocity vector and lift_up so it works
## for point-mass and rigid-body aircraft alike. The foe is ground truth for
## now; radar occlusion and detection will be added as a later observation mode.
func _obs() -> Array:
	var s := _me.state
	var t := _foe.state
	var v := s.velocity
	var speed := maxf(v.length(), 1.0)
	var fwd := v / speed
	var up := (s.lift_up - fwd * s.lift_up.dot(fwd)).normalized()
	if up.length() < 0.5:
		up = Vector3.UP
	var right := fwd.cross(up).normalized()
	var rel := t.position - s.position
	var rng := maxf(rel.length(), 1.0)
	var rel_v := t.velocity - v
	var ground := _sim.ground_height(s.position.x, s.position.z)
	var o: Array = [
		s.altitude() / 10000.0,
		(s.position.y - ground) / 10000.0,
		speed / 400.0,
		s.mach,
		s.throttle,
		s.afterburner,
		s.speedbrake,
		s.integrity,
		float(s.ammo) / 500.0,
		float(s.flares) / 30.0,
		float(s.stores.size()) / 8.0,
		s.load_factor / 9.0,
		s.alpha,
		fwd.y,
		up.y,
		rel.dot(right) / 10000.0,
		rel.dot(up) / 10000.0,
		rel.dot(fwd) / 10000.0,
		rng / 10000.0,
		rel_v.dot(right) / 400.0,
		rel_v.dot(up) / 400.0,
		rel_v.dot(fwd) / 400.0,
		-rel_v.dot(rel / rng) / 400.0,
		t.velocity.length() / 400.0,
		t.altitude() / 10000.0,
		t.integrity,
		(t.velocity / maxf(t.velocity.length(), 1.0)).dot(-rel / rng),
		_sim.time / _max_time,
	]
	return o
