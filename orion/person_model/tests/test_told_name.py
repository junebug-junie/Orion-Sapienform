from orion.person_model.told_name import told_name_in


def test_a_told_name_counts_whole_and_written_as_a_name():
    assert told_name_in("then Hazel wrote", "Hazel") and told_name_in("HAZEL's boat", "Hazel")
    assert not told_name_in("her hazel eyes", "Hazel") and not told_name_in("Hazelnut", "Hazel")
    assert told_name_in("so Hazel  Ash wrote", "Hazel Ash")
    assert not told_name_in("so Hazel wrote", "Hazel Ash") and not told_name_in("Hazel ash trees", "Hazel Ash")
    assert told_name_in("so Mossy wrote", "mossy") and not told_name_in("a mossy stone", "mossy")     # told without a capital
    assert told_name_in("so Ana de Quillon wrote", "Ana de Quillon") and not told_name_in("x", " ")
    assert told_name_in("O\N{RIGHT SINGLE QUOTATION MARK}Dell wrote", "O'Dell")
