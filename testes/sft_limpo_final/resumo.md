# Testes: sft_limpo_final

70 pedidos (pedido) x 3 amostras | temperatura 0.7 | top-k 50 | seed 2026

| execução | params | perda final | palavras | personagens | terminou | traço duplo | rep3 | palavras/texto |
|---|---|---|---|---|---|---|---|---|
| sft_limpo_estudo3ep_1M_30k | 918,592 | 2.7323 | 23% | 80% | 89% | 0/210 | 2.6% | 335 |
| sft_limpo_estudo3ep_3M_30k | 2,623,616 | 2.2515 | 28% | 85% | 95% | 0/210 | 1.9% | 311 |
| sft_limpo_estudo3ep_7M_30k | 6,886,080 | 1.9175 | 40% | 87% | 93% | 0/210 | 1.7% | 299 |
| sft_limpo_estudo3ep_9M_30k | 8,392,960 | 1.8734 | 40% | 87% | 94% | 0/210 | 1.8% | 305 |
| sft_limpo_estudo3ep_13M_30k | 12,457,280 | 1.7672 | 39% | 85% | 93% | 1/210 | 1.8% | 306 |
| sft_limpo_estudo3ep_22M_30k | 22,618,752 | 1.6310 | 42% | 85% | 93% | 0/210 | 1.3% | 299 |
| sft_limpo_estudo3ep_33M_30k | 32,515,584 | 1.5793 | 43% | 89% | 94% | 0/210 | 1.3% | 301 |

## Aderência às palavras por público

| execução | 3 a 5 | 6 a 8 | 9 a 11 | 12 a 14 |
|---|---|---|---|---|
| sft_limpo_estudo3ep_1M_30k | 22% | 22% | 28% | 19% |
| sft_limpo_estudo3ep_3M_30k | 39% | 29% | 31% | 18% |
| sft_limpo_estudo3ep_7M_30k | 40% | 36% | 43% | 39% |
| sft_limpo_estudo3ep_9M_30k | 42% | 33% | 48% | 37% |
| sft_limpo_estudo3ep_13M_30k | 44% | 39% | 46% | 29% |
| sft_limpo_estudo3ep_22M_30k | 43% | 46% | 45% | 33% |
| sft_limpo_estudo3ep_33M_30k | 52% | 37% | 49% | 40% |

## Exemplos (mesmos pedidos, primeira amostra)

### Pedido 1

```
Tipo: texto sobre história
Tema: Marechal Rondon e as linhas telegráficas no interior do Brasil
Foco: o que causou o acontecimento e quais foram as consequências
Público: crianças de 6 a 8 anos
Formato: uma criança conversando com um robô professor, em perguntas e respostas
Analogia: a escola
Palavra: varal
Tom: emocionante
Tamanho: longa
```

**sft_limpo_estudo3ep_1M_30k**

— Oi, Professor Robô! Você viu meu telescópio?

— Olá, pequeno explorador! Que bom saber que ele foi como o primeiro homem que viveu há muito tempo atrás, lá no meio da Europa. Imaginem que cada família tem um país diferente, sabe? O Brasil era como um grande campo de futebol, só que em vez de jogos, eram muito bons, sabe? Só que lá no início, a cidade era bem maior que a nossa.

— Nossa! Como eles faziam?

— Não era bem assim, viu? Eles não tinham muito celular, tanto mesmo, mas eram muito inteligentes. Eles usavam fios feitos de madeira, tipo madeira, e usavam até ele. Era como tentar montar um quebra-cabeça gigante, mas aí, um jogo gigante, chamado “cola”.

— Nossa, que complicado! E o que aconteceu?

— Aí, surgiu o Marechal Rondon. Ele foi o “monato Eustal” pelos seus homens, que viviam em cidades grandes, que estavam indo para lugares distantes. Eles queriam saber tudo sobre o passado.

— Que legal! Mas o que aconteceu com eles?

— Bem, ele teve a importância de entender melhor o mundo, estudar e entender tudo! Ele contou histórias de como a vida das pessoas era diferente. As escolas de samba eram como grandes placas de rua.

— Nossa, que chato! Então, por causa disso, tudo mudou?

— Exatamente! A vida ficou bem mais difícil. E no começo, as notícias chegavam mais rápido, e a vida era meio assim. E essas mensagens foram obrigadas a organizar a sociedade do Brasil, como organizar uma grande cidade.

— Que legal! Mas como ele fez isso?

— Ele tinha uma ideia! Ele inventou um sistema de comunicação e a calcular o motor do Marechal Rondon. Ele fez a luz da lua, para a festa da cidade. Com ela, a luz se espalhou por todo o país!

— Que legal! Então ele era tipo um novo amigo na escola e queria mostrar que queria mostrar que era importante.

— Isso aí! Ele ajudou o Brasil a se comunicar melhor e a trabalhar com seus líderes. Ele mostrou que, mesmo sendo pequeno, podia fazer coisas incríveis, mas ainda que os marinheiros tinham que ir para a escola, sem precisar de alguém que podia precisar.

— Que legal! Então, ele foi um evento incrível! Um museu hoje para ser um lugar onde todos pudessem viver na cidade no Brasil, e eles poderiam aprender a fazer melhor coisas juntos.

— Exatamente! Agora, que tal um presente especial para mostrar a nossa história?

**sft_limpo_estudo3ep_3M_30k**

— Oi, Professor Robô! Você sabe por que o Brasil é tão importante? É só pra falar com gente?

— Olá, pequeno explorador! Que bom que você perguntou! Sim, você me contou sobre o Marechal Rondon e como ele chegou até nós. Ele foi muito importante para o Brasil.

— O Marechal Rondon? Tipo o quê?

— Ele era um homem muito inteligente, vivia no interior do Brasil. A vida não era fácil, sabia? Imagine que você está estudando um jogo de pega-pega, sabe? Você precisa de pistas para chegar ao final. O Marechal Rondon queria enviar um sinal para Marechal Rondon para mostrar que ele era forte, inteligente como um homem!

— Nossa, que legal! E o que ele fez?

— Ele começou a organizar uma expedição: cada linha enviada levava a uma mensagem importante. Era tipo esperar a professora de matemática mais rápido para ela! Antes dele, a comunicação era difícil e demorava muito mais para chegar. Era como esperar que a professora não desse provdo pra ajudar o professor, só para deixar tudo mais difícil.

— Então, o Marechal Rondon tinha um plano?

— Exatamente! Ele teve uma ideia brilhante: usar uma linha telefônica, que conectava as pessoas e dizia “não”. Foi como tirar a linha do seu caderno para o professor, sabe? Ele queria enviar mensagens rapidamente para seus amigos e familiares.

— Uau! Mas o que ele fez?

— Ele pediu ajuda ao governo ao governo da floresta para liderar o país. Em troca, ele escreveu cartas levando informações rapidamente. Essas cartas ajudaram a conectar o Brasil!

— Que legal! Mas por que eles precisavam tanto para falar de sábate?

— Porque antigamente, era difícil viajar de um lugar para outro. Muito tempo atrás, não podia levar notícias rápido e muita gente queria chegar logo! Era como esperar um rio cheio de água e terra para brincar, né? A expedição era difícil.

— E o Marechal Rondon ajudou a unir as pessoas?

— Isso mesmo! Ele foi um tênis gigante, um aparelho que conecta as pessoas, levando mensagens importantes para toda a nossa cidade. Ele foi um herói!

— Incrível! Então, o Marechal Rondon queria unir o Brasil!

— Isso mesmo! Ele queria criar um jeito mais rápido de conectar pessoas e conectar informações rapidamente. Ele queria que as pessoas pudessem seguir seus caminhos, mesmo que fossem tão distantes.

— Que legal! Então, ele continuou estudando e escrevendo, mas agora sabia que podia ajudar os indígenas a terem sua própria vida, mesmo que pareça difícil.

— Com certeza, Professor! Você está certo! O Marechal Rondon ajudou a conectar o Brasil! Vamos continuar explorando o mundo?

**sft_limpo_estudo3ep_7M_30k**

— Oi, Robozinho! O que foi que está mostrando fotos antigas? Eles disseram que eram muito longe!

— Olá, pequeno explorador! Que legal você perguntou! Senta aqui que eu te conto. Era bem distante daqui. Imagine que você quer mandar uma mensagem para sua avó que mora longe... Como fazer isso?

— É como pedir pro professor dizer “pare”?

— Exatamente! Mas imagine que você precisa mandar um livro gigante só pra falar com ele, sem precisar esperar a resposta. Seria como esperar muito tempo, viu? Demorava meses para mandar uma carta! Isso era um problema enorme.

— Nossa, que chato! Então, o que o Marechal Rondon fez?

— Ele liderou uma viagem bem longa. Imagine um ônibus cheio de pessoas. Antes do telefone, era difícil falar com quem estava longe. Ele queria ajudar essas pessoas a falarem mais rápido, rapidinho! E também queria que o Brasil crescesse mais rápido.

— Tipo quando a gente precisa mandar uma mensagem super secreta pra alguém que mora longe?

— Boa comparação! O Marechal Rondon era muito inteligente e corajoso. Ele liderou a expedição por muitos lugares do Brasil.

— Uau! Demorou muito pra chegar?

— Sim, demorou bastante! A floresta era densa, cheia de árvores altas e animais selvagens. Mas ele viu que as pessoas que viviam nessas regiões eram muito inteligentes e trabalhadoras.

— E como ele fez isso?

— Ele usou fios fininhos – tipo aqueles fios que a gente aperta no celular – para enviar mensagens em código secreto. Era como ter um super poder para mandar mensagens rapidinho!

— Legal! Mas o que aconteceu depois?

— Depois que ele terminou de conectar as cidades, todo mundo queria saber o que acontecia em outras terras. Assim, as notícias viajavam mais rápido! As pessoas podiam saber o que estava acontecendo em outras cidades em outros países, como se estivessem em outro país.

— Legal! Então, o Marechal Rondon ajudou as pessoas a viverem melhor?

— Isso mesmo! Ele nos mostrou que, mesmo sendo diferentes, podemos aprender uns com os outros. E que, às vezes, precisamos da ajuda dos amigos para resolver um problema: como conseguir o que é melhor para todos.

— Incrível! Agora eu entendi! É como aprender algo novo na escola. Primeiro, a gente entende como as coisas funcionam, mas depois percebe que podemos nos conectar e aprender juntos!

— Exatamente! Você tem razão! O Marechal Rondon nos ensinou a importância de conversar, compartilhar informações e nunca parar de aprender.

**sft_limpo_estudo3ep_9M_30k**

— Oi, Professor Robô! Você sabe como era o Brasil antes dos celulares e da internet? Era muito diferente?

— Olá, pequeno explorador! Que bom que perguntou! Antes de tudo isso, o Brasil era um grande movimento de comunicação. Imagine que você quer conversar com seus amigos que moram do outro lado do país. Você escreve, escreve, escuta… mas às vezes você precisa falar com alguém que mora bem longe, lá na frente. Era mais ou menos assim. As notícias demoravam muito para chegar.

— Nossa, que chato! Mas como as pessoas faziam coisas importantes antes de ter internet?

— Boa pergunta! Antigamente, quando alguém queria falar com alguém que morava longe, escreviam cartas ou mandavam cartas. Demorava dias, às vezes semanas, para chegar ao destino. Não tinha celular, nem televisão, nada disso! Era tudo mais complicado.

— Então, como resolveram esse problema de mensagens?

— Aí entra a grande mudança! Rondon, um homem muito inteligente, teve uma ideia brilhante: construir uma linha de fios bem forte, conectando o mato. É como montar um quebra-cabeça gigante, com muitas peças diferentes – cada pedaço um fiozinho pra conectar tudo. Esses fios eram como um fio mágico que unia as pessoas.

— Uau! E como era esse fio?

— Era enorme! Tinha formatos diferentes, como linhas telegráficas, sabe? As mensagens chegavam mais rápido e chegavam mais rápido. Ele mostrou que era possível levar notícias rápido, como se estivéssemos em um grande álbum de fotos da nossa cidade.

— Legal! Mas como ele conseguiu fazer isso?

— Bem, ele usou muita força, muita paciência e muita inteligência. Ele sabia onde colocar os fios, como um mapa mostra onde encontrar as madeiras mais altas. Com um fio forte e muita paciência, ele conseguiu construir o telégrafo. Imagine que cada fio era como uma peça de um quebra-cabeça enorme. Cada peça representa um passo no outro.

— E depois disso, todo mundo pôde falar?

— Exatamente! As pessoas podiam ouvir notícias, músicas, tudo! Era como se todo mundo pudesse saber o que estava acontecendo no mesmo lugar, em outros países. Antes, só alguns podiam ouvir o que estava acontecendo no Brasil. Agora, as notícias podiam viajar de um lado pro outro, mesmo no outro!

— Que legal! Então, tudo começou porque as pessoas queriam ajudar umas às outras?

— Isso mesmo! As linhas de fios ajudaram a conectar o país e a melhorar a vida de muitas pessoas. E tudo começou com um homem chamado Rondon, o primeiro a pensar em como conectar o Brasil. Ele provou que, com coragem e união, podemos realizar coisas incríveis!

**sft_limpo_estudo3ep_13M_30k**

— Oi, Robozinho! Você sabe como o Brasil ficou tão bonito? E tem internet hoje?

— Olá, pequeno explorador! Que bom que você está curioso! O Brasil é bem distante, sabia? Mas vamos falar de um herói muito importante chamado Marechal Rondon. Ele foi um herói da ideia de conectar o país inteiro!

— Um herói? Tipo um super-herói?

— Quase! Imagine assim: lembra daquele desenho que você vai desenhar no caderno? Você queria mandar mensagens para alguém que estivesse longe, certo? O Marechal Rondon também queria fazer isso, mas em vez de escrever, ele escrevia cartas e mandava por todo o país!

— Nossa, que difícil! Demorava muito tempo pra chegar!

— Exatamente! Era quase como fazer uma lista enorme da escola de alunos, só que em vez de lápis e papel, usavam bichos e pessoas para contar coisas. E demorava dias, às vezes semanas, para chegar ao destino!

— Uau! Então, como eles conseguiam falar com alguém que morava em outro lugar?

— Boa pergunta! O Marechal Rondon liderou um grupo de homens para construir o interior do Brasil, bem no meio da mata. Eles enfrentaram rios, florestas densas e animais selvagens, tudo para ajudar a conectar o nosso país. Foi muita gente trabalhando duro!

— Deve ter demorado muito para ter essas mensagens chegarem!

— Sim, foi muito demorado! Imagine ter que levar todos os seus brinquedos e livros de uma vez só! Difícil, né?

— Credo! Então, como eles fizeram?

— Eles construíram postes, pontes e muita coisa! Usaram macarrão – aquele macarrão que você come – para fazer as mensagens ficarem mais claras. E também usaram fios e eletricidade para enviar mensagens.

— Que incrível! Mas por que era tão importante comunicar?

— Porque antes, as notícias demoravam dias para chegar de um lugar para outro. Se algo importante acontecesse, como um incêndio ou um incêndio, demorava semanas para passar de um lugar para outro. Com o Marechal Rondon, foi como ter um jeito seguro de contar tudo o que acontecia.

— Ah, entendi! Ele ajudou a vencer um desafio de comunicação!

— Isso aí! Ele aprendeu muito com os povos indígenas, que conheciam a floresta como ninguém. Eles sabiam quais plantas curavam doenças e quais animais podiam prever o futuro.

— E como a gente aprende sobre o passado hoje?

— Essa é uma parte importante da nossa história! As linhas telegráficas eram como um redete gigante levando notícias e informações para todos os cantos do Brasil. Quando alguém chegava numa cidade nova, a notícia trazia boa notícia. Era como se o Brasil inteiro estivesse correndo numa prova e contasse histórias de todo o mundo!

— Que legal! Então, o Marechal Rondon foi um herói porque nos deu o telégrafo para avisar sobre os problemas do nosso país?

— Exatamente! Ele nos mostrou que, com coragem, inteligência e trabalho duro, podemos construir coisas incríveis. E isso continua nos fascinando até hoje!

— Eu quero ser um herói quando crescer! Quero ajudar o Brasil a

**sft_limpo_estudo3ep_22M_30k**

— Oi, Robô! Você sabe por que o Brasil é tão grande?

— Olá! É uma ótima pergunta! Antes de tudo mudar, imagine que o Brasil era como uma sala de aula muito, muito grande, quase do tamanho da sala de aula. E essa sala tinha vários caminhos, mas ninguém sabia como conectar tudo. Era difícil falar com quem estava longe.

— Tipo quando a professora pede ajuda pra gente na prova e cada um leva no seu lugar?

— Exatamente! Algo parecido aconteceu com o governo. Eles queriam entender melhor o nosso país, saber das notícias e das coisas que estavam acontecendo lá atrás. Precisavam de uma forma mais rápida de falar umas com as outras, sem precisar de fios mágicos.

— Mas como eles fizeram isso, Robô? Foi mágica?

— Não foi mágica, mas quase! Imagine que você está tentando fazer um desenho perfeito, mas falta um lápis. Você vai precisar de vários materiais diferentes, certo? E se você precisasse mandar uma mensagem rápida, tipo uma mensagem, para um amigo que mora em outra cidade?

— Ah, sim! A gente ia ficar pensando: “Como vou falar com ele agora?”.

— Isso! Então, surgiu uma ideia genial: construir linhas de telégrafo, como se fossem fios invisíveis, conectando todas as cidades. O telégrafo usava eletricidade para enviar mensagens, como vozes e músicas.

— Uau! Mas como eles fizeram isso? Era uma bagunça?

— Quase isso! Eles usaram um sistema chamado telégrafo. Você já brincou com um varal cheio de roupas, certo? Nela, tinha desenhos, mensagens escritas e informações importantes. Só que, quando alguém chegava ao lugar, podia receber a mensagem de um jeito diferente, usando sinais elétricos! Esses sinais de socorro eram transmitidos pelos fios até chegar ao outro lado.

— Nossa, que incrível! Tipo um varal gigante conectando todas as cidades!

— Isso mesmo! Com essas linhas de telégrafo, foi possível comunicar melhor com o país. Agora, podia falar com alguém que morava longe, pedir ajuda em caso de emergência, quase como se estivesse em uma rede de comunicação.

— Que legal! Então, por causa do Marechal Rondon, nosso país ficou mais perto?

— Sim! Ele ajudou a unir o Brasil. As pessoas puderam saber o que estava acontecendo em outras partes do país, receber notícias importantes e até mesmo conversar com amigos que moravam em outros estados. Antes, tudo demorava muito mais. Era como se o Brasil fosse um varal cheio de novidades, levando a informação para todos os cantos!

— E como isso mudou a nossa vida hoje?

— Olha só: graças ao Marechal Rondon e a tantos outros que ajudaram a construir o Brasil, temos internet, rádio, celular... Tudo isso tem raízes nas linhas de telégrafo. E quando você usa o telefone para falar com alguém que está longe, você está conectado.

— Então, o Marechal Rondon foi tipo um super-herói da comunicação?

— De certo modo! Ele usou a força do trabalho de muitas pessoas e a união de muitos povos para construir um país inteiro. Ele queria que o

**sft_limpo_estudo3ep_33M_30k**

— Oi, Robozinho! O que foi que o Marechal Rondon chegou no Rio de Janeiro?

— Olá, pequeno explorador! O Marechal Rondon foi um herói muito importante para o nosso país. Ele ajudou a juntar todas as pessoas que viviam lá. Sabe como é quando a gente precisa pedir ajuda pra professora? É mais ou menos assim.

— Ah, entendi! Mas como era antes das linhas de telefone?

— Imagine que você precisa contar para seus amigos que fez uma festa de aniversário muito grande, mas eles estão longe. Você poderia escrever uma carta, certo? E mandar na carta até eles. Demoraria dias, às vezes semanas! Era difícil saber o que estava acontecendo em outras cidades, especialmente na costa.

— Nossa, que chato! E quem ajudou o Marechal Rondon nessa aventura?

— Ele era um homem muito inteligente e corajoso. Antes dele, as pessoas de alguns lugares do Brasil não sabiam quase nada sobre o que acontecia nas outras regiões. Era como tentar montar um quebra-cabeça enorme, com peças que não encaixam! A descoberta dele foi tão importante que ele organizou equipes de homens para construir as primeiras linhas de fios, tipo aqueles fios que você vê na praça.

— Uau! Mas como eles sabiam onde cada linha estava? Não tinham celular!

— Exatamente! Eles usavam mapas, estudaram o vento e as estrelas. Foi um trabalho difícil, viu? Era perigoso, cheio de perigos. E ainda tinham que atravessar rios, escalar montanhas… tudo para chegar ao “alegria” o tempo todo.

— Que aventura! E como eles conseguiam saber o que estava acontecendo lá longe, tão longe?

— Eles usavam sinais elétricos, como pontos e traços – tipo um disco de vinil. Esses sinais chegavam através de fios. Mas era tudo muito complicado. Imaginem tentar falar com alguém que mora em outro estado sem poder mandar uma mensagem rápida!

— Credo! Então, o Marechal Rondon juntou todos esses fios e as levou para construir essas linhas?

— Isso mesmo! Ele liderou uma equipe incrível, com muitos homens, para levar os fios pela mata fechada. Eles enfrentaram rios, bichos selvagens e pessoas que não queriam passar. Era como montar um varal de roupas numa festa: você precisa de roupas, mas também precisa de algo para ajudar a deixar tudo liorado.

— E conseguiu?

— Sim! Em 25 de maio de 1920, Rondon liderou uma expedição gigantesca para construir as linhas de telégrafo. A primeira linha foi construída lá no Mato Grosso e depois no Rio Grande do Sul. Quando tudo ficou pronto, foi como se tivessem ganhado um novo superpoder!

— Incrível! Então, antes tinha que esperar muito tempo para saber das coisas e passar por aquilo?

— Isso mesmo! Antes, quando precisávamos falar com alguém que morava longe, escrevíamos cartas e enviamos mensageiros. Agora, podia enviar mensagens em minutos, semanas, meses! Pensa numa mensagem instantânea, rapidinho!

— Que legal! O Marechal Rondon foi um herói, né?

— Com certeza! Ele mostrou que

### Pedido 2

```
Tipo: texto sobre história
Tema: os irmãos Wright e o primeiro voo
Foco: como era o dia a dia das pessoas naquela época
Público: crianças de 6 a 8 anos
Formato: o pai ou a mãe respondendo às perguntas do filho antes de dormir
Analogia: um mapa do tesouro
Palavra: rainha
Tom: alegre
Tamanho: média
```

**sft_limpo_estudo3ep_1M_30k**

— Filho, já está tarde, hora de ir pra cama! Mas eu fiquei pensando nisso hoje… O que foi?

— Pai, hoje vamos falar sobre o 14 de samamba, chamado Telescópio Espacial. Mas como foi isso? Ele foi um cientista muito famoso!

— Boa pergunta! Imagine que você está num mapa do tesouro, certo? Você sabe que você está procurando um tesouro, mas não sabe nada! O espaço é meio diferente. Só que, há muito tempo, o cara era um negócio incrível. Eles queriam descobrir como o espaço era difícil, sabe? Era como tentar achar o tesouro numa caixa cheia de desenhos de um lugar grande.

— Tipo se alguém estivesse tentando fazer um carrinho no quintal?

— Exatamente! Só que esses irmãos, Organizavam muito, muito mais rápido! Eles estavam fazendo coisas grandes. Eles eram como amigos de Portugal, sabe? Só que em vez de construir casas, eles usavam asas e asas, eles se moviam para fazer coisas maiores e mais rápidas.

— Uau! Então eles queriam mostrar que podia levar tempo pra chegar perto do espaço?

— Sim! Eles queriam viajar por todo lado. E no fim, eles precisavam de muitas coisas para viajar. Eles queriam que o espaço fosse maior e mais fácil do que antes.

— Uau! E quando chegaram no espaço?

— Foi para cá, meu pequeno! A maioria das pessoas sentia que tinham mais liberdade. Mas aí, um dia, ele começou a voar e enviar os pássaros. Por exemplo, eles foram a um voo incrível, levando-se um sonho!

— Que legal! Mas como ele fez isso?

— Ele mostrou que, mesmo em três lugares, muitas pessoas foram juntando os pássaros como o vento e a chuva. É como se ele quisesse conhecer um tesouro escondido. Foi como se um tesouro tivesse chegado em lugares diferentes.

— Que legal! Mas eles descobriram que muitos cientistas também queriam ter voz e viver bem assim. Ele foi um homem muito inteligente e inteligente!

— É verdade. Às vezes, o céu parece menor e cheio de estrelas, sabe? Mesmo quando estamos sem medo.

**sft_limpo_estudo3ep_3M_30k**

— Filho, já está tarde! Que horas são! Vamos dormir?

— Pai, me conta uma história! Uma bem antiga, mas que quer falar sobre pessoas que viveram há tanto tempo atrás. Mas... como era antes deles voar?

— Boa pergunta! Imagine assim, meu querido: você gosta de desenhar, certo? E hoje vamos falar sobre algo incrível: como os aviões voam e conseguem ver o céu? Os pássaros têm asas! Mas voar também é difícil, viu?

— É mesmo? Eu não sei, mas eu quero saber como eles voam.

— Exatamente! Há muito tempo atrás, um homem chamado Pedro Aztel estava pensando numa coisa chamada voo. Ele queria um jeito de controlar o movimento das pessoas. Ele queria entender como as pessoas conseguiam voar, como precisavam de aviões e como conseguiam coisas novas.

— Então ele queria fazer um avião que voasse?

— Isso aí! Ele chamou esse desejo de “rególica”. Era como ter um mapa do tesouro, sabe? Um mapa do tesouro!

— Um mapa secreto? Que legal! Mas como ele foi fazer?

— Aí entra a parte incrível dele. No início, ele era meio que um mapa do tesouro, sabe? Um mapa que mostrava onde procurar o tesouro, onde encontrar a melhor busca. Era como descobrir qual tesouro encontrar no tesouro!

— Uau! Tipo descobrir um tesouro escondido?

— Isso mesmo! Ele chamou esse “radioatividade”. Mas ele não desistiu. Ele inventou como asas de asas, um pouquinho de vento e até mesmo um avião – como um raio!

— Nossa, então ele teve uma ideia brilhante? Tipo, um passo de cada vez?

— Isso mesmo! Ele criou um formato de asas que ajudava a controlar o ar, como se quisesse usar um raio. Imaginem que você quer desenhar um mapa do tesouro, certo? Assim, seu irmão aprende a usar o mapa para mostrar onde está o tesouro. Com ele, as pessoas conseguiam criar algo ainda melhor.

— Que legal! Então, antes dele, as pessoas não tinham tantas pessoas no avião voando?

— Isso mesmo! Eles tentavam imitar os pássaros, fazer asas, ajudar a levantar voo. Era como usar a imaginação para criar o mapa do tesouro, só para pensar em soluções para os problemas.

— Que incrível! Agora vou sonhar com asas! Boa noite, pai… Boa noite!

**sft_limpo_estudo3ep_7M_30k**

— Filho, já está tarde, hora de ir pra cama! Mas antes, o que você queria saber hoje?

— Pai, a professora falou sobre aviões e gente voando. Mas eu não entendi bem... Por que eles são tão famosos na época?

— Boa pergunta! Imagine que há muito tempo atrás, as pessoas não tinham celulares nem televisão. Era tudo bem diferente. Elas não tinham essa tecnologia toda. Como ir para outro lugar? Como tentar descobrir o caminho certo? Era mais ou menos assim também.

— Nossa, que chato! E como descobriram o avião?

— Foi aí que entrou um senhor chamado Wilbur. Ele era cientista, sabe? Um cara que gostava de observar tudo e tinha muitas ideias brilhantes! Ele queria criar uma máquina que pudesse voar, como um pássaro.

— Um pássaro? Como assim?

— Imagine o nosso mapa do tesouro, filho. Para encontrar o tesouro, precisamos observar cada detalhe, cada detalhe… E cada passo é como procurar um tesouro escondido. No começo, o pássaro voa meio atrapalhado, mas depois a gente encontra o “tesouro”! O avião deles era assim: um cara tentando imitar o vento.

— Que legal! E aí, ele conseguiu?

— Sim! Em 1903, nos Estados Unidos, eles construíram um aviãozinho chamado Vostok 1. Ele voava por alguns segundos, mas foi suficiente para mostrar que era possível. Foi como encontrar o último pedaço do mapa do tesouro e finalmente conseguir descobrir o caminho!

— Uau! E o que aconteceu depois?

— Depois desse primeiro voo, as pessoas ficaram curiosas! Começaram a construir aviões grandes, que seguiam os animais e a forma das aves. Foi como encontrar o tesouro no mapa! As pessoas ficaram maravilhadas!

— Então, foi assim que nasceu o primeiro voo de um avião?

— Exatamente! Foi como encontrar a rainha do mapa numa ilha distante. Antes, viajar era complicado. As pessoas demoravam dias para chegar lá. Depois do 10 vezes, viajavam para outros países, como Estados Unidos e Rússia.

— Legal! E agora?

— Agora, podemos ir para lugares distantes e ir para outros países em poucas horas! Podemos viajar para outros países, conhecer outros países… Tudo isso porque alguém teve uma ideia brilhante de tentar voar. Agora, chega mais perto para tentar!

— Que bom que tudo ficou bem! Acho que vou sonhar com asas e aviões!

— Bons sonhos, campeão! Amanhã tem mais histórias!

**sft_limpo_estudo3ep_9M_30k**

— Filho, já está tarde! Que história você quer ouvir hoje?

— Pai, me conta sobre aviões! Como será que eles conseguiam voar?

— Boa pergunta! Era muito emocionante imaginar como seria voar como um passarinho voando. Imagine só: ninguém tinha conseguido fazer isso antes!

— Uau! Quem inventou isso?

— Vários cientistas trabalharam nisso juntos, meu filho. Um deles, chamado Orville, foi um deles. Eles eram meio diferentes de nós, né? Eles também tinham características diferentes. Eles adoravam observar os pássaros. E também queriam ver como eles voavam.

— Voar como um pássaro?

— Não, meu querido. É muita coisa pra um só avião, como tentar descobrir onde está o tesouro escondido. Acontece que, há muitos anos atrás, as pessoas já tinham coisas em comum: adoravam observar as estrelas, o vento e até mesmo como ele fazia as coisas.

— Ah, tipo quando eu fico olhando pro céu à noite?

— Exatamente! Os irmãos Wright foram dois pioneiros americanos, lá na Inglaterra. Eles começaram a estudar tudo sobre aviões. Transportavam horas por horas, dias, semanas... Era como ter um mapa do tesouro, sabe? Um mapa secreto, todo mundo queria descobrir coisas novas.

— E quando eles finalmente conseguiram?

— Quando finalmente conseguiram voar! Em 1903, lá estava ele, o primeiro voo de um aviãozinho, o Tistlango. Foi rapidinho! Imagina, um pouquinho de medo, mas também cheio de orgulho.

— Nossa! E aí, o que aconteceu depois?

— Depois desse primeiro voo, outras pessoas começaram a construir aviões maiores e mais seguros. As pessoas começaram a melhorar a tecnologia, a fazer viagens mais rápidas e a criar aviões melhores. As cidades também começaram a crescer, porque tinham mais tempo livre para viajar.

— E isso mudou alguma coisa?

— Boa pergunta! A partir daquele dia, muita coisa mudou. As pessoas perceberam que era possível voar mais alto e rápido. Começaram a construir aviões maiores e mais rápidos. Hoje, temos aviões que nos ajudam a viajar para lugares distantes, levando pessoas de um lugar para outro em outro.

— Então, por causa do avião, hoje podemos subir no céu e explorar o mundo?

— Isso mesmo! O mundo sempre foi um lugar cheio de possibilidades. Um mundo cheio de possibilidades e descobertas. Agora, vamos dormir, pequeno explorador. Amanhã vamos conversar sobre outra aventura histórica!

**sft_limpo_estudo3ep_13M_30k**

— Filho, já está tarde! Que horas são? Vamos dormir, hein? Mas antes, me conta uma coisa bem legal. Você sabe como as pessoas começaram a ficar muito tempo atrás?

— Não, papai! Elas tinham televisão?

— Sim, sim, mas nem sempre foi assim! Há muito tempo, as pessoas só tinham cartas e carta. Demorava dias para chegar ao outro lado do país! Imagine querer ir para outro lugar… seria difícil, né? Era quase como procurar um tesouro num mapa gigante, cheio de lugares desconhecidos.

— Uau! E como era fazer um avião?

— Bem, eles tinham uma pequena ideia: um avião chamado 14-Bis. Era um avião diferente de tudo que já tinham visto. Ele tinha um motor forte, meio estranho, mas podia levar alguém para cima, para cima.

— Nossa! E por que ele queria voar?

— É que ele queria construir uma máquina que pudesse girar sobre a água, igual a gente faz quando monta um barco de papel na areia. Ele queria mostrar que a Terra era redonda, como uma bola. Aquela foi a grande descoberta!

— Então, o 14-Bis tentou várias vezes até conseguir?

— Exatamente! Depois de muitos testes e tentativas, finalmente conseguiu! Em 1906, num lugar chamado Kitty Hawk, na Carolina do Norte, eles mostraram ao mundo que era possível voar! Foi rapidinho, só alguns segundos, mas foi suficiente para mostrar que era possível!

— Uau! E por que isso foi tão importante?

— Porque mudou tudo! Agora, os aviões podem viajar para lugares distantes rapidinho, conhecer outras pessoas e até mesmo entregar cartas e encomendas mais rápido. As pessoas começaram a receber notícias de lugares muito, muito distantes. Isso ajudou os aviões a se espalharem rapidamente, como se tivessem um mapa do tesouro que mostrava onde estão os caminhos para chegar a qualquer lugar!

— Que incrível! Então, tudo começou porque as pessoas queriam ir mais longe?

— Isso mesmo! A história nos mostra que, mesmo quando as coisas parecem impossíveis, podemos sonhar alto e trabalhar duro para alcançar nossos objetivos. Agora, fecha os olhinhos e sonha com viagens incríveis, combinado? Amanhã tem mais histórias para contar!

**sft_limpo_estudo3ep_22M_30k**

— Filho, já está tarde! Hora de ir para a cama. Mas você disse que queria saber sobre aviões hoje, lembra? Então, vamos falar de dois irmãos muito inteligentes chamados Wilbur e Orville Wright.

— Papai, quem eram eles? Parecem tão famosos!

— Ah, eles eram Wilbur e Orville! Eles viviam nos Estados Unidos, há bastante tempo atrás. Eles adoravam observar pássaros. Percebiam como eles voavam, como usavam suas asas… Como se fosse um pássaro que consegue ficar no ar, sabe? Um pássaro voa mesmo!

— Uau! E como eles fizeram isso?

— Bom, eles começaram a construir muitos modelos de aeronaves. Imagina que você tem um grupo de amigos que gosta muito de coisas diferentes. Vocês têm brinquedos, mas seus amigos preferem jogos diferentes. Às vezes, um deles pega um brinquedo dele e não deixa ninguém mais brincar. Os irmãos Wright fizeram algo parecido. Eles estudaram, testaram, testaram…

— Por quê?

— Porque eles queriam entender como o vento funciona. Sabiam que o vento sopra forte, mas também porque ele tem que fazer o vento certo, como um raio que te puxa para baixo. Eles também tinham um jeito de ver o que tinha além do horizonte, de ver onde o vento estava.

— Que legal! E como eles descobriram o segredo?

— Foi um trabalho em equipe! Muitos homens e mulheres ajudaram, estudando, desenhando e testando. Imagine que cada um deles era um mapa do tesouro no mapa. Cada um tinha uma pista para chegar ao final. Quando finalmente encontraram o mapa certo, todo mundo ficou feliz e curioso!

— Nossa! E o que aconteceu depois que eles construíram os primeiros aviões?

— Aconteceu tudo bem rápido! No começo, só os pássaros voavam por perto de suas asas. Mas depois, eles inventaram um avião pequeno, bem simples. Ele tinha asas e podia levantar voo! Era como ter um superpoder!

— Como um superpoder?

— Exatamente! Com o tempo, as pessoas foram entendendo que os aviões eram fortes e seguros. Começaram a construir aviões maiores, menores, mais rápidos... E finalmente, chegamos aos aviões que vemos hoje! Eles foram os primeiros aviões que permitiam que pessoas viajassem muito mais rápido e longe.

— Que incrível! Então, eles abriram caminho para os aviões?

— Sim, meu pequeno explorador! Eles abriram caminho para os aviões que vemos hoje. Eles nos ensinaram que, com curiosidade e esforço, podemos aprender coisas novas e tornar o mundo um lugar melhor. Agora, fecha os olhinhos e sonha com os aviões! Amanhã tem mais histórias para contar.

**sft_limpo_estudo3ep_33M_30k**

— Filho, já está tarde! Que horas são? Vamos dormir, hein? Mas antes, o que você queria saber hoje?

— Pai, a professora falou sobre aviões. Ela disse que eles voam muito alto! Como foi que isso aconteceu? Era mesmo tão fácil assim?

— Boa pergunta! Sabia que há muito tempo atrás, as pessoas não tinham celulares nem televisão? Elas só conseguiam conversar com quem estava perto delas. Uma viagem longa era quase como procurar um tesouro numa ilha enorme, sabe? Você precisa encontrar tudo que tem pra mostrar pros amigos, certo?

— Sim! Para encontrar o tesouro!

— Exatamente! Então, imagine que você está procurando um tesouro escondido, mas só encontra um mapa e ainda não sabe onde ele está. O avião também era assim: meio complicado e cheio de poeira, e precisava de um jeito de voar controlado.

— Ah, entendi! Uma busca longa!

— Isso mesmo! Os irmãos Wright, Wilbur e Orville, ficaram pensando nisso. Eles moravam nos Estados Unidos, lá nos Estados Unidos, e gostavam muito de observar os pássaros. Viram como eles pulam para tentar ficar no ar.

— E eles pensaram: “Nós também podemos fazer alguma coisa!”

— Foi aí que começaram a construir coisas! Eles fizeram muitos testes, muitas tentativas até conseguirem uma máquina que realmente voasse de verdade. No começo, seus aviões eram meio estranhos, meio bagunçados. Mas eles não desistiram! Eles estudaram como os pássaros voavam, fizeram desenhos, até construíram seus próprios modelos de aviões.

— Tipo quando a gente tenta fazer um avião de papel e ele cai logo de cara?

— É uma ótima comparação! Eles precisavam entender como o vento afetaria o voo, como ele afetaria. Imaginem que vocês estão brincando de esconde-esconde, mas o vento está sempre mudando de direção. Os irmãos Wright faziam isso com o avião – tentavam entender como as asas funcionavam.

— Uau! E aí, o que aconteceu depois?

— Depois de muitos testes e ajustes, finalmente conseguiram! Em 1903, num lugar chamado Kitty Hawk, na Carolina do Norte, eles realizaram o primeiro voo controlado de um avião! Ficou no ar por um instante, só alguns segundos, mas foi suficiente para mostrar que era possível voar!

— Nossa, que legal! Mas por que eles queriam tanto voar?

— Porque era um sonho enorme! Eles queriam provar que podia voar como os pássaros. E hoje temos aviões enormes que nos levam para lugares distantes rapidinho!

— Que emocionante! Agora vou sonhar com aviões! Boa noite, pai!

