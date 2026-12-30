def test_verify_after_restore_discloses_only_own_locate_response():
    import json

    from textaware.review_contract import Journal, SEATS, Vote, digest, scenes

    j = Journal(seed=42)
    a, b = SEATS
    responses = {
        a: [("unique", (3, 2)), ("multiple", None),
            ("unique", (8, 2)), ("invalid", None)],
        b: [("unique", (8, 2)), ("unique", (3, 2)),
            ("unidentifiable", None), ("unique", (8, 2))],
    }
    expected = {}

    for seat in SEATS:
        for _ in scenes():
            ticket = j.next_card(seat, "describe")["ticket"]
            assert j.submit(Vote(ticket, seat, "describe", "fine"),
                            revision=j.revision)

    for seat in SEATS:
        for choice, point in responses[seat]:
            ticket = j.next_card(seat, "locate")["ticket"]
            click = {} if point is None else dict(
                point=point, display=(12, 6), clockwise=0,
            )
            assert j.submit(Vote(ticket, seat, "locate", choice, **click),
                            revision=j.revision)
            expected[seat, ticket] = (choice, point)

    assert j.revision == 16 and j.stage == "verify"
    saved = j.snapshot()
    pin = digest(saved)
    j = Journal.restore(42, json.loads(json.dumps(saved)), pin)
    assert digest(j.snapshot()) == pin

    for seat in SEATS:
        for target in scenes():
            card = j.next_card(seat, "verify")
            ticket = card["ticket"]
            choice, point = expected[seat, ticket]
            assert card == {
                "ticket": ticket,
                "text": target.text,
                "pixels": target.pixels,
                "original_size": target.size,
                "previous": choice,
                "original_click": point,
                "mask_box": target.box,
            }
            verdict = "accept" if choice == "unique" else choice
            assert j.submit(Vote(ticket, seat, "verify", verdict),
                            revision=j.revision)

    assert j.revision == 24 and j.stage is None
