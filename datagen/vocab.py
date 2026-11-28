"""Listas de sorteio para diversidade controlada (o truque do TinyStories).

Cada geração sorteia um substantivo, um verbo e um adjetivo obrigatórios,
além de personagens, cenário, tom, conflito, estilo, final e tamanho.
Edite à vontade: quanto mais variado, menos repetitivo fica o dataset.
"""


def _uniq(xs):
    return list(dict.fromkeys(x.strip() for x in xs if x.strip()))


NOUNS = _uniq("""
casa escola árvore bola cachorro gato passarinho flor jardim rio mar praia montanha floresta sol lua
estrela nuvem chuva vento pedra areia livro caderno lápis mochila brinquedo boneca carrinho pipa
bicicleta balão bolo pão leite fruta maçã banana laranja uva melancia sorvete chocolate biscoito sopa
arroz feijão ovo queijo mesa cadeira cama travesseiro cobertor janela porta telhado escada chave caixa
cesta garrafa copo prato colher panela fogão geladeira relógio espelho lâmpada vela lanterna mapa
tesouro barco navio avião trem ônibus carro foguete ponte estrada caminho rua praça parque feira
mercado padaria hospital fazenda sítio quintal horta semente folha galho raiz grama cogumelo abelha
borboleta formiga minhoca sapo peixe tartaruga coelho cavalo vaca galinha pato porco ovelha macaco
leão elefante girafa onça jacaré papagaio coruja baleia golfinho urso raposa lobo rato aranha joaninha
vaga-lume ninho chapéu sapato meia casaco vestido camiseta guarda-chuva óculos anel colar coroa castelo
rei rainha dragão fada gigante robô monstro bruxa mágico pirata palhaço circo música tambor violão
flauta apito desenho pintura tinta papel cola tesoura carta presente festa aniversário amigo amiga
irmão irmã mãe pai avó avô tio tia primo vizinho professora médico bombeiro padeiro carteiro jardineiro
pescador agricultor cozinheiro motorista dentista cientista astronauta explorador sonho segredo
surpresa medo coragem alegria saudade promessa ideia pergunta resposta problema jogo corrida time gol
futebol campo rede cerca poço fonte lago cachoeira ilha caverna deserto vulcão arco-íris trovão
relâmpago sombra luz noite dia manhã tarde inverno verão primavera outono semana hora telefone
computador televisão rádio câmera foto quadro museu biblioteca cinema teatro banco balanço escorregador
gangorra piscina toalha sabão escova dente cabelo mão pé olho nariz boca orelha coração barriga joelho
voz sorriso lágrima abraço nome número letra palavra história cor cheiro barulho silêncio chão parede
canto buraco sacola moeda cofrinho bilhete convite medalha troféu prêmio bandeira barraca fogueira
binóculo lupa ímã bússola régua quebra-cabeça dado peteca pião ioiô cabana jarra xícara chá mel milho
pipoca cenoura tomate batata abóbora alface coco manga caju goiaba mandioca tapioca berço bebê filhote
capivara tucano jabuti tamanduá preguiça mico farol sótão porão varal regador carrinho-de-mão
vassoura balde lancheira uniforme recreio quadra apito estojo borracha giz lousa
""".split())

VERBS = _uniq("""
andar correr pular nadar voar subir descer cair levantar sentar deitar dormir acordar sonhar comer
beber cozinhar plantar regar colher pescar cantar dançar tocar desenhar pintar escrever ler contar
falar gritar sussurrar ouvir escutar olhar ver procurar encontrar esconder achar perder ganhar guardar
dividir emprestar devolver trocar comprar vender pagar construir consertar quebrar montar abrir fechar
empurrar puxar carregar levar trazer buscar chegar sair entrar voltar partir viajar visitar esperar
ajudar cuidar proteger salvar abraçar sorrir rir chorar brincar jogar chutar pegar segurar soltar
amarrar cortar colar dobrar lavar limpar varrer arrumar pensar lembrar esquecer aprender ensinar
explicar perguntar responder descobrir inventar imaginar decidir escolher tentar conseguir começar
terminar continuar parar mudar crescer florescer brilhar apagar acender esquentar esfriar molhar secar
derreter cheirar provar sentir tremer assustar acalmar confiar prometer desculpar perdoar agradecer
convidar comemorar compartilhar explorar observar medir pesar somar girar rolar balançar escorregar
tropeçar mergulhar flutuar latir miar zumbir piscar assobiar bater saltar escalar cavar enterrar
embrulhar preparar servir misturar assar mexer sacudir apertar morder mastigar respirar descansar
fugir seguir guiar mostrar apontar chamar avisar vencer empatar resolver combinar economizar
""".split())

ADJECTIVES = _uniq("""
feliz triste alegre bravo calmo nervoso curioso corajoso medroso tímido gentil educado teimoso
preguiçoso esperto inteligente engraçado sério bonito grande pequeno enorme minúsculo alto baixo
comprido curto largo estreito pesado leve rápido lento forte fraco novo velho antigo moderno limpo
sujo molhado seco quente frio gelado morno claro escuro brilhante colorido vermelho azul amarelo
verde roxo rosa branco preto marrom cinza dourado prateado macio duro áspero liso redondo quadrado
pontudo fofo cheiroso gostoso salgado doce azedo amargo barulhento silencioso quieto agitado cansado
animado sonolento faminto doente saudável generoso honesto sincero leal paciente impaciente cuidadoso
distraído desastrado atrapalhado misterioso mágico estranho diferente especial comum raro perigoso
seguro difícil fácil simples cheio vazio aberto fechado perdido sozinho orgulhoso envergonhado
surpreso assustado preocupado aliviado grato contente emocionado zangado ciumento carinhoso sábio
bobo travesso sapeca valente ágil tranquilo ventoso chuvoso ensolarado nublado florido enfeitado
quebrado inteiro distante próximo escondido secreto famoso simpático desconfiado feroz manso
selvagem delicado frágil sonhador criativo trabalhador organizado bagunceiro amigável solidário
""".split())

NAMES = _uniq("""
Ana|Beatriz|Clara|Davi|Enzo|Felipe|Gabriel|Helena|Isabela|João|Júlia|Laura|Lucas|Luíza|Manuela|
Mariana|Matheus|Miguel|Nina|Otávio|Pedro|Rafael|Sofia|Theo|Valentina|Vitória|Arthur|Bernardo|Heitor|
Lorenzo|Benício|Cecília|Alice|Lívia|Giovanna|Maria Eduarda|Lara|Yasmin|Kauã|Caio|Thiago|Bruno|
Rodrigo|Diego|Igor|Leonardo|Samuel|Benjamin|Antônio|Francisco|Raimundo|Severino|Joaquim|Bento|Iara|
Jaci|Raoni|Kauê|Ayla|Taína|Moema|Ceci|Luana|Bianca|Camila|Daniela|Fernanda|Gabriela|Larissa|Letícia|
Marina|Natália|Renata|Tati|Bia|Malu|Duda|Nico|Juca|Dudu|Lulu|Zezinho|Chiquinho|Amanda|Carla|Emanuel|
Jorge|Marcos|Paulo|Vicente|Rosa|Margarida|Dona Cida|Seu Zé|Vovó Lúcia|Vovô Tonho|Tia Nena|Tio Beto|
Akira|Aisha|Omar|Yuki|Kwame|Lin|Sami|Ingrid|Hugo|Elisa|Rita|Sara|Tomás|Vera|Wagner|Zoe
""".replace("\n", "").split("|"))

ANIMAL_SPECIES = _uniq("""
um cachorro|uma gata|um coelho|uma tartaruga|um passarinho|um macaco|um elefante|uma formiga|uma coruja|
um sapo|um porquinho|um pato|uma raposa|uma onça|um tucano|um jabuti|uma capivara|um tamanduá|
um bicho-preguiça|uma joaninha|um papagaio|uma girafa|um ratinho|uma abelha|um golfinho|um peixinho|
uma vaca|uma galinha|um cavalo|uma ovelha|um tatu|um mico-leão-dourado|um lobo-guará|uma borboleta|
uma minhoca|um caracol
""".replace("\n", "").split("|"))

PET_NAMES = _uniq("""
Pipoca|Biscoito|Paçoca|Tico|Fumaça|Pingo|Mel|Bolota|Faísca|Pituca|Tobias|Amora|Feijão|Jujuba|Cacau|
Bolinha|Trovão|Floquinho|Pirulito|Sardinha|Café|Canjica|Quindim|Pé-de-Pano|Lili|Zumzum|Tufão|Pitoco
""".replace("\n", "").split("|"))

SETTINGS = _uniq("""
a escola|o recreio da escola|a sala de aula|a feira de domingo|a casa da avó|o quintal de casa|a praia|
um sítio no interior|uma floresta|a beira de um rio|uma cidade grande|um ônibus a caminho da escola|
a padaria do bairro|a biblioteca|um acampamento|uma festa junina|uma festa de aniversário|a cozinha de casa|
um parque de diversões|o zoológico|um barco de pescador|uma ilha pequena|uma montanha|uma vila de pescadores|
o sertão|a Floresta Amazônica|o Pantanal|uma fazenda|um circo|uma nave no espaço|um castelo antigo|
um reino encantado|o fundo do mar|uma caverna|uma rua tranquila|um prédio de apartamentos|a praça da cidade|
um jardim florido|uma horta comunitária|o campinho de futebol|um museu|um trem|um aeroporto|um mercado|
uma noite de lua cheia|um dia de tempestade|uma loja de brinquedos|uma excursão da escola|um carnaval de rua|
uma cidade pequena do interior|uma aldeia|um farol|o sótão de uma casa velha|uma estação de trem|
uma chácara|um lago|uma cachoeira|um ateliê de pintura|um laboratório de ciências|um hospital|
uma loja de bicicletas|uma oficina de consertos|a varanda de casa
""".replace("\n", "").split("|"))

TONES = ["alegre", "engraçado", "emocionante", "calmo e acolhedor", "um pouco triste", "misterioso",
         "aventureiro", "divertido e bobo", "poético", "inspirador", "nostálgico", "de suspense leve",
         "carinhoso", "curioso e cheio de descobertas"]

FEATURES = {
    "diálogo": "tenha pelo menos três falas de diálogo entre personagens, usando travessão (—)",
    "reviravolta": "algo inesperado aconteça e mude o rumo da história",
    "lição de moral": "a história ensine uma lição, mostrada pelas ações e não por um sermão",
    "final triste": "a história tenha um final triste ou agridoce",
    "prenúncio": "um detalhe que aparece no começo ganhe importância no final",
    "conflito": "um personagem queira algo e encontre um obstáculo claro",
    "humor": "aconteça uma situação engraçada",
    "repetição": "uma frase curta se repita ao longo da história, como nos livros para crianças pequenas",
    "por quê": "um personagem pergunte por que algo acontece e outro explique de um jeito simples",
    "cooperação": "o problema só seja resolvido quando os personagens trabalham juntos",
    "causa e consequência": "fique bem claro por que cada coisa acontece (porque..., então..., por isso...)",
}

CONFLICTS = _uniq("""
perdeu um objeto de que gostava muito|brigou com o melhor amigo|tem medo do escuro|é o primeiro dia de aula|
quer participar de algo, mas dizem que é pequeno demais|quebrou algo e precisa contar a verdade|
a chuva estragou o passeio|encontrou um animal machucado|está com ciúme do irmão que acabou de nascer|
não sabe nadar e todos vão para a piscina|esqueceu o presente do amigo|não quer dividir o brinquedo|
se perdeu no caminho de volta|quer muito vencer uma competição|o melhor amigo vai se mudar|
tem vergonha de cantar na frente dos outros|as plantas da horta não crescem|alguém da família ficou doente|
houve um mal-entendido entre amigos|prometeu algo e esqueceu|quer um bichinho, mas os pais não deixam|
tem medo de um cachorro grande|a pipa ficou presa na árvore|faltou luz em casa à noite|o bolo queimou|
perdeu o ônibus|chegou um colega novo que não fala português|quer aprender a andar de bicicleta|
uma tempestade se aproxima|acharam um mapa misterioso|ouviram um barulho estranho à noite|
a bola caiu no quintal do vizinho bravo|quer ajudar, mas acaba atrapalhando|o dinheiro do cofrinho não dá|
esqueceu a fala da peça da escola|o time está perdendo o jogo|a ponte do riacho caiu|
o passarinho fugiu da gaiola|a professora pediu um trabalho difícil|precisa fazer um amigo novo
""".replace("\n", "").split("|"))

ENDINGS = ["feliz", "surpreendente", "aberto, deixando o leitor imaginar o que vem depois", "engraçado",
           "com reconciliação e um abraço", "circular, terminando parecido com o começo",
           "tranquilo, com os personagens indo dormir", "com uma pequena lição"]

STORY_STYLES = [
    "narração em terceira pessoa com alguns diálogos",
    "narração em terceira pessoa com alguns diálogos",
    "narração em primeira pessoa, contada pelo personagem principal",
    "quase só diálogo, com pouca narração entre as falas",
    "fábula com animais que falam e uma moral clara no final",
    "conto de fadas moderno",
    "páginas de diário escritas por uma criança",
    "uma avó ou avô contando a história para os netos",
    "uma carta escrita por um personagem para outro",
]

AUDIENCES = [
    ("crianças de 3 a 5 anos", "frases bem curtas, palavras muito simples e um pouco de repetição", 0.25),
    ("crianças de 6 a 8 anos", "frases curtas e vocabulário do dia a dia", 0.35),
    ("crianças de 9 a 11 anos", "vocabulário simples, frases claras e alguns detalhes a mais", 0.28),
    ("adolescentes de 12 a 14 anos", "linguagem simples e natural, sem palavras difíceis", 0.12),
]

# (rótulo, min_palavras, max_palavras, peso)
LENGTHS = [
    ("bem curta", 100, 180, 0.25),
    ("curta", 180, 300, 0.40),
    ("média", 300, 450, 0.25),
    ("longa", 450, 600, 0.10),
]

# ------------------------------- História ---------------------------------- #
HISTORY_TOPICS = _uniq("""
a descoberta do fogo pelos primeiros humanos|as pinturas nas cavernas|o começo da agricultura|
a invenção da roda|a construção das pirâmides do Egito|os hieróglifos egípcios|o rio Nilo e o Egito Antigo|
a invenção da escrita na Mesopotâmia|o Código de Hamurabi|a Grande Muralha da China|a invenção do papel na China|
a invenção da bússola|a Rota da Seda|os Jogos Olímpicos na Grécia Antiga|a democracia em Atenas|
os filósofos gregos Sócrates, Platão e Aristóteles|Arquimedes e a alavanca|a Biblioteca de Alexandria|
Alexandre, o Grande|o Império Romano|as estradas e os aquedutos romanos|Júlio César|
a erupção do Vesúvio e a cidade de Pompeia|os números indo-arábicos e a invenção do zero|
os maias e seu calendário|os astecas e a cidade de Tenochtitlán|os incas e Machu Picchu|
a história do chocolate e o cacau dos povos da América|os vikings e seus barcos|
os castelos e cavaleiros da Idade Média|a peste negra|os samurais do Japão|o Império Mongol de Gengis Khan|
a viagem de Marco Polo|as viagens de Ibn Battuta|Mansa Musa e o Império do Mali|as bibliotecas de Timbuktu|
o Grande Zimbábue|os polinésios navegando pelo oceano Pacífico|as estátuas da Ilha de Páscoa|
a invenção da imprensa por Gutenberg|Leonardo da Vinci|o Renascimento|as Grandes Navegações|
a viagem de Cristóvão Colombo em 1492|a chegada da esquadra de Pedro Álvares Cabral ao Brasil em 1500|
a volta ao mundo da expedição de Fernão de Magalhães|os povos indígenas do Brasil antes de 1500|
Copérnico e a ideia de que a Terra gira em torno do Sol|Galileu Galilei e o telescópio|
Isaac Newton e a gravidade|a Revolução Industrial e as máquinas a vapor|o primeiro trem a vapor|
a Revolução Francesa|a independência dos Estados Unidos|Simón Bolívar e a independência na América do Sul|
a chegada da família real portuguesa ao Brasil em 1808|a Independência do Brasil em 1822|
Tiradentes e a Inconfidência Mineira|o ciclo do ouro em Minas Gerais|o ciclo do café no Brasil|
o açúcar no Brasil colonial|Zumbi e o Quilombo dos Palmares|a abolição da escravidão no Brasil em 1888|
a Proclamação da República no Brasil em 1889|Dom Pedro II e seu interesse pela ciência|
a imigração italiana, japonesa e de outros povos para o Brasil|a fundação da cidade de São Paulo|
a fundação da cidade do Rio de Janeiro|Machado de Assis|a Semana de Arte Moderna de 1922|
Oswaldo Cruz e a saúde pública no Brasil|Carlos Chagas e a doença de Chagas|
Vital Brazil e o soro contra picada de cobra|Marechal Rondon e as linhas telegráficas no interior do Brasil|
Santos Dumont e o 14-bis|os irmãos Wright e o primeiro voo|a invenção da lâmpada elétrica|
a invenção do telefone|a invenção do rádio|a invenção da televisão|a invenção da bicicleta|
a invenção dos óculos|a história do relógio|a história do dinheiro e das moedas|
Marie Curie e a radioatividade|Louis Pasteur e as vacinas|Alexander Fleming e a descoberta da penicilina|
a vacina contra a poliomielite|o fim da varíola no mundo|Florence Nightingale e a enfermagem|
Charles Darwin e a viagem do navio Beagle|a descoberta dos fósseis de dinossauros|
os mamutes e a era do gelo|Ada Lovelace e o primeiro programa de computador|Albert Einstein|
a descoberta da estrutura do DNA|o primeiro computador eletrônico|o nascimento da internet|
a Torre Eiffel|a Estátua da Liberdade|o Cristo Redentor|o naufrágio do Titanic|o Canal do Panamá|
a Primeira Guerra Mundial, contada de forma simples e sem violência explícita|
a Segunda Guerra Mundial, contada de forma simples e sem violência explícita|
a criação da ONU|a Declaração Universal dos Direitos Humanos|Mahatma Gandhi e a luta sem violência|
Martin Luther King e os direitos civis|Nelson Mandela e o fim do apartheid|a queda do Muro de Berlim|
a conquista do voto pelas mulheres|a corrida espacial|Yuri Gagarin, o primeiro ser humano no espaço|
a chegada do ser humano à Lua em 1969|a Estação Espacial Internacional|o telescópio espacial Hubble|
Roald Amundsen e a chegada ao Polo Sul|Edmund Hillary e Tenzing Norgay no topo do Everest|
a construção de Brasília|a história do futebol no Brasil|a história das Olimpíadas modernas|
a história do carnaval no Brasil|a história da festa junina|a história do café, da Etiópia ao mundo|
os fenícios e o alfabeto|Confúcio e a China antiga|a Muralha de Adriano|os primeiros mapas do mundo
""".replace("\n", "").split("|"))

HISTORY_ANGLES = [
    "como era o dia a dia das pessoas naquela época",
    "o que causou o acontecimento e quais foram as consequências",
    "uma curiosidade verdadeira e interessante sobre o tema",
    "as pessoas envolvidas e o que elas queriam ou sentiam",
    "como isso mudou a vida que temos hoje",
    "qual problema as pessoas estavam tentando resolver",
    "como era antes e como ficou depois",
]

HISTORY_STYLES = [
    "um avô ou uma avó contando a história para um neto curioso, com diálogo",
    "uma professora explicando para a turma, com perguntas dos alunos",
    "dois amigos conversando depois de uma visita ao museu",
    "narração simples em terceira pessoa, como um livro infantil de história",
    "narração simples em terceira pessoa, como um livro infantil de história",
    "uma criança inventada que vive naquela época conta como é o seu dia (os personagens são inventados, mas os fatos históricos são reais)",
    "um guia de museu conversando com um grupo de crianças",
    "o pai ou a mãe respondendo às perguntas do filho antes de dormir",
    "uma criança conversando com um robô professor, em perguntas e respostas",
]

ANALOGY_DOMAINS = ["a escola", "a cozinha de casa", "um jogo de futebol", "brincadeiras de criança",
                   "uma família", "uma feira", "um formigueiro", "uma receita de bolo", "um quebra-cabeça",
                   "uma corrida", "um time", "uma árvore crescendo", "um videogame",
                   "blocos de montar", "uma viagem de ônibus", "um mapa do tesouro", "um grupo de amigos",
                   "uma horta", "uma festa de aniversário", "um recreio"]
