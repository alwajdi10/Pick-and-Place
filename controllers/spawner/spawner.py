from controller import Supervisor
import random
import os

# === 1. CONFIGURATION ===
TIME_STEP            = 32
TYPE_CHANGE_INTERVAL = 20000
SPAWN_X, SPAWN_Y, SPAWN_Z = 0.805085, 4.3239, 0.23067

BOX_TYPES = [
    {
        "name": "BOX_A",
        "size": "0.1 0.1 0.1",
        "qr_texture": "C:/Users/HP/Documents/my_project/controllers/spawner/qrcode_BOX_A.png"
    },
    {
        "name": "BOX_B",
        "size": "0.1 0.1 0.1",
        "qr_texture": "C:/Users/HP/Documents/my_project/controllers/spawner/qrcode_BOX_B.png"
    },
    {
        "name": "BOX_C",
        "size": "0.1 0.1 0.1",
        "qr_texture": "C:/Users/HP/Documents/my_project/controllers/spawner/qrcode_BOX_C.png"
    },
]

# === 2. INITIALISATION ===
supervisor     = Supervisor()
root           = supervisor.getRoot()
children_field = root.getField("children")
spawned_nodes  = []
box_counter    = 0

receiver = supervisor.getDevice("receiver")
if receiver is None:
    print("=" * 60)
    print("[FATAL] Device 'receiver' not found on the Supervisor robot.")
    print("  Fix: select Supervisor node → children → Add → Receiver → channel=1")
    print("=" * 60)
    raise RuntimeError("Missing 'receiver' device.")

receiver.enable(TIME_STEP)
receiver.setChannel(1)

first_spawn_done = False
arm_is_free      = False
waiting_for_arm  = False


def cleanup_existing_boxes():
    known_prefixes = tuple(bt["name"] for bt in BOX_TYPES)
    n          = children_field.getCount()
    to_remove  = []
    for i in range(n):
        node = children_field.getMFNode(i)
        if node is None:
            continue
        def_name = node.getDef()
        if def_name and def_name.startswith(known_prefixes):
            to_remove.append(node)
    if to_remove:
        print(f"[CLEANUP] Found {len(to_remove)} leftover box(es) — removing …")
        for node in to_remove:
            try:
                name = node.getDef()
                node.remove()
                print(f"[CLEANUP]   Removed: {name}")
            except Exception as e:
                print(f"[CLEANUP]   Could not remove: {e}")
    else:
        print("[CLEANUP] Conveyor is clean.")


cleanup_existing_boxes()


def get_face_pose(sx, sy, sz, face_name):
    offset = 0.001
    if face_name == "front":  return f"0 0 {sz/2 + offset}",  "0 1 0 0"
    if face_name == "back":   return f"0 0 -{sz/2 + offset}", "0 1 0 3.1416"
    if face_name == "right":  return f"{sx/2 + offset} 0 0",  "0 1 0 1.5708"
    if face_name == "left":   return f"-{sx/2 + offset} 0 0", "0 1 0 -1.5708"
    if face_name == "top":    return f"0 {sy/2 + offset} 0",  "1 0 0 -1.5708"
    return "0 0 0", "0 0 0 0"


def spawn_box(box_type, box_id):
    name = f"{box_type['name']}_{box_id}"
    dims = [float(d) for d in box_type["size"].split()]
    sx, sy, sz = dims[0], dims[1], dims[2]
    tex = box_type["qr_texture"].replace("\\", "/")

    use_texture = os.path.exists(tex)
    if not use_texture:
        print(f"[WARN] Texture not found: {tex}")

    # ── ONLY visible faces — bottom is excluded because it rests on the belt
    # and can never be detected by any camera. Both selected faces will carry
    # the SAME QR texture (same class) — no mixing of classes on one box.
    visible_faces  = ["front", "back", "right", "left", "top"]
    selected_faces = random.sample(visible_faces, 2)

    print(f"[SPAWN] {name} | type={box_type['name']} | "
          f"QR on faces: {selected_faces} "
          f"(both carry the same label: {box_type['name']})")

    qr_nodes = ""
    if use_texture:
        for face in selected_faces:
            pos, rot = get_face_pose(sx, sy, sz, face)
            qr_size  = min(sx, sy, sz) * 0.6

            # Both faces use the EXACT same tex — one class per box, always
            qr_nodes += f"""
        Pose {{
            translation {pos}
            rotation {rot}
            children [ Shape {{
                appearance Appearance {{
                    texture ImageTexture {{ url [ "{tex}" ] }}
                }}
                geometry Plane {{ size {qr_size} {qr_size} }}
            }} ]
        }}"""

    vrml = f"""
DEF {name} Solid {{
  translation {SPAWN_X} {SPAWN_Y} {SPAWN_Z}
  children [
    Shape {{
      appearance PBRAppearance {{
        baseColor 0.70 0.55 0.40
        roughness 1.0
        metalness 0.0
      }}
      geometry Box {{ size {sx} {sy} {sz} }}
    }}
    {qr_nodes}
  ]
  boundingObject Box {{ size {sx} {sy} {sz} }}
  physics Physics {{ density 500 }}
}}
"""
    try:
        children_field.importMFNodeFromString(-1, vrml)
        node = supervisor.getFromDef(name)
        if node:
            spawned_nodes.append(node)
            return True
    except Exception as e:
        print(f"[ERROR] Failed to create {name}: {e}")
        return False


def remove_old_boxes(max_boxes=5):
    global spawned_nodes
    while len(spawned_nodes) > max_boxes:
        old = spawned_nodes.pop(0)
        try:
            old.remove()
            print("[REMOVE] Old box removed (limit reached)")
        except Exception as e:
            print(f"[ERROR] Failed to remove: {e}")


def check_receiver():
    got_done = False
    while receiver.getQueueLength() > 0:
        msg = receiver.getString()
        print(f"[RECV] Message from arm: '{msg}'")
        if msg == "DONE":
            got_done = True
        receiver.nextPacket()
    return got_done


# === 3. MAIN LOOP ===
type_timer         = 0
current_type_index = 0

print("=" * 60)
print("SUPERVISOR — Box Spawner with QR Codes")
print(f"Sync mode       : event-driven (DONE signal from arm)")
print(f"First spawn     : immediate on startup")
print(f"Type change     : every {TYPE_CHANGE_INTERVAL}ms")
print(f"Available types : {[b['name'] for b in BOX_TYPES]}")
print(f"QR rule         : both faces carry the SAME class — no mixing")
print(f"Face rule       : bottom face always excluded — never detectable")
print("=" * 60)

while supervisor.step(TIME_STEP) != -1:

    type_timer += TIME_STEP

    if type_timer >= TYPE_CHANGE_INTERVAL:
        current_type_index = (current_type_index + 1) % len(BOX_TYPES)
        type_timer = 0
        print(f"[TYPE] Changed → {BOX_TYPES[current_type_index]['name']}")

    if check_receiver():
        arm_is_free     = True
        waiting_for_arm = False
        print("[SYNC] Arm is free — ready to spawn next box")

    current_box = BOX_TYPES[current_type_index]

    if not first_spawn_done:
        print("[SPAWN] First box — spawning immediately")
        spawn_box(current_box, box_counter)
        box_counter      += 1
        first_spawn_done  = True
        waiting_for_arm   = True
        arm_is_free       = False
        remove_old_boxes(max_boxes=7)

    elif arm_is_free and not waiting_for_arm:
        print("[SPAWN] Arm done — spawning next box")
        spawn_box(current_box, box_counter)
        box_counter     += 1
        waiting_for_arm  = True
        arm_is_free      = False
        remove_old_boxes(max_boxes=7)

    else:
        if waiting_for_arm:
            print("[WAIT] Waiting for arm to finish …")