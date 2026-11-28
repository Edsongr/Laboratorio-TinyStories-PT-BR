"""Listas de sorteio para letras de música, poemas e poesias."""
from vocab import _uniq

GENRES = _uniq("""
MPB|samba|pagode|bossa nova|sertanejo raiz|sertanejo universitário|forró|baião|xote|axé|frevo|rock|
pop|pop rock|rap|reggae|música infantil|cantiga de roda|moda de viola|toada|marchinha de carnaval|
samba-enredo|balada romântica|folk acústico|brega romântico|piseiro|samba-canção|choro cantado|indie
""".replace("\n", "").split("|"))

THEMES = _uniq("""
amor à primeira vista|saudade de quem foi embora|amizade de infância|a cidade natal|a vida no interior|
uma viagem de estrada|o mar e os pescadores|trabalho e esforço|superar uma dificuldade|festa de São João|
carnaval|futebol de várzea|a avó que cozinhava|o primeiro amor da escola|um coração partido|reencontro|
mudança de cidade|a chuva no sertão|a seca|o pôr do sol|a noite na cidade grande|sonhos para o futuro|
a mãe|o pai|um cachorro companheiro|a natureza|a floresta|um rio que corre|o tempo que passa|a juventude|
a velhice|esperança|liberdade|a estrada|um trem que parte|uma carta que nunca chegou|ciúme|perdão|
a rotina do trabalhador|a feira de domingo|o samba no quintal|a lua|as estrelas|um amor de verão|
uma despedida no aeroporto|voltar para casa|a primeira vez no mar|os amigos do bairro|a cidade acordando|
uma tempestade|o café da manhã em família|um violão velho|o rádio da avó|o amor que não deu certo|
dias melhores|o orgulho da origem|a colheita|a pescaria|o vaqueiro|uma viagem de navio|a chuva de verão|
um aniversário|um casamento|um bebê que nasceu|crescer|a infância|brincadeiras de rua|o ônibus lotado|
a vida de artista|recomeçar|o celular e a solidão|uma mensagem não respondida|um café na esquina|
a beira da praia|o farol|o vento|as estações do ano|a primavera|o quintal|uma receita de família|
o forró de sábado|a quadrilha junina|Natal em família|a virada do ano|a última noite antes da viagem|
um amigo que partiu|o primeiro emprego|a formatura|o bairro onde cresci|a lua de São Jorge|o boteco da esquina|
a vida simples|o trânsito da cidade|uma bicicleta velha|o circo que chegou na cidade|a escola de samba
""".replace("\n", "").split("|"))

MOODS = ["alegre", "melancólico", "romântico", "nostálgico", "esperançoso", "divertido", "dançante",
         "reflexivo", "apaixonado", "sereno", "saudoso", "bem-humorado", "épico", "terno"]

POVS = [
    "em primeira pessoa (eu)",
    "em segunda pessoa, falando diretamente com alguém (você)",
    "em terceira pessoa, contando a história de um personagem",
]

# Esquemas de rima pedidos: [ABC], [ABAB], [AABB], [ABCC]
RHYME_SCHEMES = {
    "ABC": "versos que NÃO rimam entre si (verso branco), em blocos de 3 versos",
    "ABAB": "rima alternada: o 1º verso rima com o 3º, e o 2º rima com o 4º",
    "AABB": "rima emparelhada: o 1º verso rima com o 2º, e o 3º rima com o 4º",
    "ABCC": "só os dois últimos versos de cada estrofe rimam entre si (o 3º com o 4º); o 1º e o 2º não rimam",
}

SONG_STRUCTURES = [
    ["Verso 1", "Refrão", "Verso 2", "Refrão"],
    ["Verso 1", "Refrão", "Verso 2", "Refrão"],
    ["Verso 1", "Verso 2", "Refrão", "Verso 3", "Refrão"],
    ["Verso 1", "Pré-refrão", "Refrão", "Verso 2", "Pré-refrão", "Refrão"],
    ["Verso 1", "Refrão", "Verso 2", "Refrão", "Ponte", "Refrão"],
    ["Introdução", "Verso 1", "Refrão", "Verso 2", "Refrão", "Final"],
    ["Verso 1", "Refrão", "Verso 2", "Refrão", "Verso 3", "Refrão"],
]

# Poemas: formas fixas. "usa_esquema" = aplica um dos 4 esquemas sorteados.
POEM_FORMS = [
    ("quadras", "de 3 a 5 estrofes de 4 versos", True),
    ("quadras", "de 3 a 5 estrofes de 4 versos", True),
    ("trova", "de 2 a 4 quadras com versos de 7 sílabas, bem musicais", True),
    ("poema narrativo", "que conta uma pequena história em 4 a 6 estrofes de 4 versos", True),
    ("poema infantil", "de 3 a 5 estrofes curtas, divertido e fácil de decorar", True),
    ("balada", "de 4 a 6 estrofes de 4 versos, contando uma história", True),
    ("tercetos", "de 3 a 5 estrofes de 3 versos", True),
    ("soneto", "de 14 versos: dois quartetos e dois tercetos (rima ABBA ABBA CDC DCD)", False),
    ("cordel", "de 4 a 6 sextilhas, com rima nos versos pares (ABCBDB), contando um causo", False),
    ("sequência de haicais", "de 3 a 5 haicais, cada um com 3 versos curtos sobre a natureza ou o cotidiano", False),
    ("acróstico", "em que a primeira letra de cada verso forma a palavra indicada", False),
]

# Poesia: formas mais livres
POETRY_FORMS = [
    ("verso livre", "de 8 a 20 versos, sem métrica fixa"),
    ("prosa poética", "de 2 a 4 parágrafos curtos com linguagem poética e imagens fortes"),
    ("poema curto", "de 6 a 10 versos, com uma imagem central"),
    ("ode", "celebrando algo simples do cotidiano, de 10 a 20 versos"),
    ("elegia", "sobre perda ou saudade, de 10 a 20 versos"),
    ("poema em forma de carta", "endereçado a alguém, de 10 a 20 versos"),
    ("poema de memória", "sobre uma lembrança de infância, de 10 a 20 versos"),
]
