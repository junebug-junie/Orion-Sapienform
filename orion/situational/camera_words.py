"""How Orion's turn and Orion's own record (orion/temporal_self) name a camera's place and the clue. No imports: some readers have no database driver."""

# Every camera of config/vision_frame_router.yaml that sees people (tests/test_face_names.py). A raw word never reaches the turn.
PLACES = {"cam0": "in the office", "carbon": "at the laptop", "walkway": "on the walkway", "doorbell": "at the door"}
HOW = {"face": "from the face", "face_enlarged": "from a small face"}
