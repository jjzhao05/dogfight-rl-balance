extends SceneTree
## RL bridge for DogFight Engineer. Runs headless inside the game project and
## talks to Python over a local TCP socket with line-delimited JSON.
##
##   godot --headless --path <game> --script <this file> -- --port=<n>
##
## Python listens, Godot connects. Commands (one JSON object per line):
##   {"cmd":"reset", "seed":1, "a":"res://data/builds/viper_phase1.json",
##    "b":"res://data/builds/eagle_baseline.json", "opponent":"scripted"|"none"|"turn",
##    "decision_ticks":30, "max_time":240}
##   {"cmd":"step", "action":[8 floats in -1..1]}
##     action = [mouse_dx, mouse_dy (+ = up), throttle rate, speedbrake, fire selected
##     weapon, fire gun, countermeasure, next weapon]. These are the player's mouse-aim
##     inputs; they go through the game's own PlayerInput / PlayerControl / FlightAssist.
##   {"cmd":"close"}
## Every reply is one JSON line: {"obs":[...], "reward":r, "done":bool, "info":{}}.
##
## Side A (team 0) is flown by the agent as a player: registered with the sim as a player
## and driven through PlayerControl (Combatant.external_control).
## Side B is the game's scripted tactical AI ("scripted") or flies straight ("none").

const OBS_SIZE := 37
const ACTION_SIZE := 8

var _peer := StreamPeerTCP.new()
var _buf := ""
var _reg: DataRegistry
var _sim: CombatSim
var _me: Combatant
var _foe: Combatant
var _pilot: RLPlayer
var _decision_ticks := 30
var _max_time := 240.0
var _prev_my_int := 1.0
var _prev_foe_int := 1.0
var _shaping := 1.0
var _prev_phi := 0.0

# Reward shaping weights (see _phi and _step). Kept small so the damage and win/loss
# terms stay the real objective: over a 240 s fight the time bonuses total <= ~0.7 and
# the potential terms telescope to at most W_AIM + W_CLOSE.
const SHAPE_GAMMA := 0.998   ## match PPO's gamma so the potential terms stay neutral
const W_AIM := 0.15          ## nose pointed at the foe (more weight when close)
const W_CLOSE := 0.10        ## closing distance, saturating at CLOSE_NEAR
const CLOSE_NEAR := 800.0
const CLOSE_FAR := 8000.0
const W_GUN_PER_S := 0.002   ## foe inside the gun cone and range
const GUN_CONE_DEG := 3.0
const W_LOCK_PER_S := 0.001  ## the game reports a lock on the foe


## The agent as a mouse-aim player. Each sim tick the action becomes a RawInput
## snapshot (a slice of the decision's mouse motion), which the game's PlayerInput
## maps to a PilotCommand for PlayerControl / FlightAssist, as for a human.
class RLPlayer extends RefCounted:
	var profile: ControlProfile = ControlProfile.load_default()
	var input: PlayerInput
	var control: PlayerControl
	var action: Array = []
	var max_mouse_px_per_s := 1600.0
	var _prev_next := false

	func _init() -> void:
		input = PlayerInput.new(profile)
		control = PlayerControl.new(profile)

	func set_action(a: Array) -> void:
		action = a

	## Weapon cycling is an edge (a key press), taken once per decision.
	func take_weapon_next() -> bool:
		var pressed := float(action[7]) > 0.0
		var edge := pressed and not _prev_next
		_prev_next = pressed
		return edge

	func raw_for_tick(dt: float) -> PlayerInput.RawInput:
		var r := PlayerInput.RawInput.new()
		var px := max_mouse_px_per_s * dt
		r.mouse_delta = Vector2(clampf(float(action[0]), -1.0, 1.0),
				-clampf(float(action[1]), -1.0, 1.0)) * px
		r.throttle = clampf(float(action[2]), -1.0, 1.0)
		r.speedbrake = float(action[3]) > 0.0
		r.fire = 1.0 if float(action[4]) > 0.0 else 0.0
		r.fire_gun = float(action[5]) > 0.0
		r.countermeasure = float(action[6]) > 0.0
		return r


## Training-stage target: a steady level banked turn (random side and bank), no weapons,
## no reaction to the agent. Between a straight-flying foe and the scripted AI.
class TurnPilot extends RefCounted:
	var bank := 1.0
	var throttle := 0.8

	func _init(rng_seed: int) -> void:
		var g := RandomNumberGenerator.new()
		g.seed = rng_seed * 104729 + 3
		bank = g.randf_range(0.4, 0.7) * (1.0 if g.randf() < 0.5 else -1.0)
		throttle = g.randf_range(0.25, 0.45)

	func controls_for(_c: Combatant, _sim: CombatSim, _dt: float) -> AircraftControls:
		var ctl := AircraftControls.new()
		ctl.bank_cmd = bank
		ctl.n_cmd = 1.0 / maxf(cos(bank), 0.3)   # holds altitude in the turn
		ctl.throttle_cmd = throttle
		return ctl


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
	_pilot = RLPlayer.new()
	_pilot.max_mouse_px_per_s = float(msg.get("max_mouse_px_per_s", 1600.0))
	_pilot.input.cam_dir = -_me.state.body_basis().z   # aim starts on the nose
	_pilot.input.aim_dir = _pilot.input.cam_dir
	_me.external_control = _pilot.control
	# Fly it as the game flies the player.
	_me.phys.vmo_eas *= CombatSim.PLAYER_OVERSPEED_LIMIT_SCALE
	_me.phys.mmo *= CombatSim.PLAYER_OVERSPEED_LIMIT_SCALE
	_sim.add_player(_me)
	var opp := str(msg.get("opponent", "scripted"))
	if opp == "none":
		_foe.ai_enabled = false
	elif opp == "turn":
		_foe.ai_enabled = false
		_foe.external_control = TurnPilot.new(int(msg.get("seed", 1)))
	_prev_my_int = _me.state.integrity
	_prev_foe_int = _foe.state.integrity
	_shaping = float(msg.get("shaping", 1.0))
	_prev_phi = _phi()
	return {"obs": _obs(), "reward": 0.0, "done": false, "info": {}}


## Potential for shaping: aim angle x range, plus closing distance. Using the change
## in potential (not the potential itself) means circling in a good spot earns nothing.
func _phi() -> float:
	var rel := _foe.state.position - _me.state.position
	var rng := maxf(rel.length(), 1.0)
	var nose := -_me.state.body_basis().z
	var cos_ang := maxf(nose.dot(rel / rng), 0.0)
	var near := clampf(1.0 - rng / CLOSE_FAR, 0.25, 1.0)
	var aim := cos_ang * cos_ang * near
	var close := 1.0 - (clampf(rng, CLOSE_NEAR, CLOSE_FAR) - CLOSE_NEAR) / (CLOSE_FAR - CLOSE_NEAR)
	return W_AIM * aim + W_CLOSE * close


## Per-second bonus for actually having the foe in the gun cone or locked.
func _hold_bonus(dt: float) -> float:
	var rel := _foe.state.position - _me.state.position
	var rng := maxf(rel.length(), 1.0)
	var nose := -_me.state.body_basis().z
	var b := 0.0
	var gun = _me.phys.gun
	if gun != null and rng <= gun.effective_range \
			and nose.dot(rel / rng) >= cos(deg_to_rad(GUN_CONE_DEG)):
		b += W_GUN_PER_S * dt
	if _me.locked and _me.lock_target == _foe:
		b += W_LOCK_PER_S * dt
	return b


func _step(action: Array) -> Dictionary:
	if _sim == null:
		return {"error": "step before reset"}
	if action.size() != ACTION_SIZE:
		return {"error": "action must have %d values" % ACTION_SIZE}
	_pilot.set_action(action)
	if _pilot.take_weapon_next():
		_pilot.control.cycle_weapon(_me, _sim)
	var n := 0
	while n < _decision_ticks and not _sim.finished and _sim.time < _max_time:
		var nose := -_me.state.body_basis().z
		var cam := _pilot.input.cam_dir.normalized()
		var up := Vector3.UP if absf(cam.y) < 0.99 else Vector3.FORWARD
		var cmd := _pilot.input.map(_pilot.raw_for_tick(_sim.dt), _sim.dt,
				Basis.looking_at(cam, up), nose)
		_pilot.control.command = cmd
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
	if _shaping > 0.0:
		var phi := 0.0 if done else _phi()
		var shaped := SHAPE_GAMMA * phi - _prev_phi + _hold_bonus(float(_decision_ticks) * _sim.dt)
		_prev_phi = phi
		reward += _shaping * shaped
		info["shaping"] = _shaping * shaped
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


## Ego-centric observation (37 floats). Frame: x right, y up (lift direction),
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
	# Aiming features. The mouse moves a hidden aim point, so the agent needs to see
	# where it is: the aim point in the nose frame, the foe in the nose frame, and the
	# foe in the aim-point frame (the aim error it is trying to null).
	var bas := s.body_basis()
	var nose_fwd := -bas.z
	var foe_dir := rel / rng
	var aim := _pilot.input.cam_dir.normalized()
	var aup := Vector3.UP if absf(aim.y) < 0.99 else Vector3.FORWARD
	var abas := Basis.looking_at(aim, aup)
	o.append_array([
		aim.dot(bas.x), aim.dot(bas.y), aim.dot(nose_fwd),
		foe_dir.dot(bas.x), foe_dir.dot(bas.y), foe_dir.dot(nose_fwd),
		foe_dir.dot(abas.x), foe_dir.dot(abas.y), foe_dir.dot(aim),
	])
	return o
