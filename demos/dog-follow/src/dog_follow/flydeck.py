"""How dog-follow appears in Flydeck: a card, a settings form, and how to start it."""

from flybrain_demo_api import DemoSpec, Option

SPEC = DemoSpec(
    id="dog-follow",
    title="Dog follow",
    summary="The fly's pursuit circuit walks the robot behind a yellow target seen by its camera.",
    module="dog_follow.cli",
    needs=(
        "Bittle X (Bluetooth or USB)",
        "Grove Vision AI V2 camera in the mouth, on its own USB-C cable to the laptop",
        "a yellow target: another robot dog, or a yellow Post-it on its back",
    ),
    moves_robot=True,
    supports_mock=True,
    options=(
        Option(
            "brain",
            "choice",
            "connectome",
            choices=(
                "connectome",
                "single-brain",
                "no-aotu019",
                "rewired",
                "random",
                "proportional",
                "bang-bang",
            ),
            label="Brain",
            help="connectome: the fly's pursuit circuit; the others are its variants and two "
            "baselines with no neurons",
        ),
        Option(
            "rotate",
            "choice",
            "90",
            choices=("0", "90", "180", "270"),
            label="Camera image turned by",
            help="degrees clockwise to make the camera image upright (90 on our Bittle X)",
        ),
        Option(
            "stop_width",
            "float",
            0.85,
            minimum=0.2,
            maximum=1.0,
            label="Stop when the target fills",
            help="share of the picture width; 0.85 is about touching the Post-it",
        ),
        Option(
            "camera_port",
            "str",
            "",
            label="Camera port",
            help="the camera's /dev/cu.usbmodem... port; empty: found by itself",
        ),
        Option("seed", "int", 0, minimum=0, maximum=99, label="Target path", mock_only=True),
    ),
    guide="README.md",
    http_port=8770,
)
