from construction_safety.association import (
    Box,
    Detection,
    HelmetState,
    associate_hardhats,
)


def detection(box: tuple[float, float, float, float], name: str) -> Detection:
    return Detection(box=Box(*box), confidence=0.9, class_name=name)


def test_hardhat_is_assigned_to_person_head_region() -> None:
    associations = associate_hardhats(
        [detection((100, 100, 300, 500), "person")],
        [detection((155, 80, 245, 145), "hardhat")],
        frame_width=640,
        frame_height=480,
    )
    assert associations[0].state is HelmetState.DETECTED
    assert associations[0].hardhat is not None


def test_one_hardhat_cannot_satisfy_two_people() -> None:
    associations = associate_hardhats(
        [
            detection((100, 100, 240, 500), "person"),
            detection((210, 100, 350, 500), "person"),
        ],
        [detection((195, 85, 255, 145), "hardhat")],
        frame_width=640,
        frame_height=480,
    )
    assert sum(item.state is HelmetState.DETECTED for item in associations) == 1
    assert sum(item.state is HelmetState.NOT_DETECTED for item in associations) == 1


def test_small_or_head_clipped_person_remains_unknown() -> None:
    associations = associate_hardhats(
        [
            detection((10, 30, 40, 90), "person"),
            detection((100, 0, 250, 400), "person"),
        ],
        [],
        frame_width=640,
        frame_height=480,
    )
    assert [item.state for item in associations] == [
        HelmetState.UNKNOWN,
        HelmetState.UNKNOWN,
    ]


def test_ambiguous_hardhat_confidence_remains_unknown() -> None:
    person = detection((100, 100, 300, 500), "person")
    hardhat = Detection(
        box=Box(155, 80, 245, 145),
        confidence=0.6,
        class_name="hardhat",
    )
    association = associate_hardhats(
        [person],
        [hardhat],
        frame_width=640,
        frame_height=480,
        confirmed_hardhat_confidence=0.7,
    )[0]
    assert association.state is HelmetState.UNKNOWN
    assert association.hardhat is hardhat
