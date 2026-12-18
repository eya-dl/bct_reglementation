import pytest

from decomposer import is_composite, split_into_subquestions


@pytest.mark.parametrize("question, attendu", [
    ("Quelles sont les conditions et modalités de rapatriement des devises ?", False),
    ("Quelles sont les conditions de rapatriement et quelles sont les sanctions en cas de non-respect ?", True),
    ("Comment déclarer un compte en devises et quand faut-il le faire ?", True),
    ("Quel est le plafond autorisé pour les opérations de change manuel ?", False),
    ("Quelles sont les obligations des banques ? Quelles sont celles des résidents ?", True),
    ("Est-ce que les non-résidents peuvent ouvrir un compte en devises ?", False),
])
def test_is_composite(question, attendu):
    assert is_composite(question) is attendu


def test_split_sur_connecteur_et():
    q = "Quel est le montant de l'allocation touristique et quelles sont les conditions pour l'obtenir ?"
    assert split_into_subquestions(q) == [
        "Quel est le montant de l'allocation touristique ?",
        "quelles sont les conditions pour l'obtenir ?",
    ]


def test_split_sur_plusieurs_points_d_interrogation():
    q = "Quelles sont les obligations des banques ? Quelles sont celles des résidents ?"
    parts = split_into_subquestions(q)
    assert len(parts) == 2
    assert all(p.endswith("?") for p in parts)


def test_question_simple_non_decoupee():
    q = "Quel est le délai de rapatriement des recettes d'exportation ?"
    assert not is_composite(q)
