# Fixed-phrase labelling guide for 12 languages

This guide defines which words belong together in a fixed-phrase highlight when a learner taps a word in Contauri (#967). It covers all 12 languages in `AppLanguages`: `en`, `es`, `ca`, `fr`, `de`, `it`, `pt`, `nl`, `pl`, `sv`, `ru`, and `uk`.

Use this file both as the human reference on #967 and as the system prompt for teacher models.

## Core test

Mark a group of two or more words in a sentence only when those words together carry a meaning their parts do not carry alone, or when they always appear together as one set expression or multi-word name.

If a learner can understand the group by translating each word on its own, do not mark it.

## Boundary rules

Apply all nine rules in order.

1. **Phrasal and separable verbs.** Include the verb and its required particle, even when other words sit between them. For example, in German "Er ruft sie morgen an", mark `["ruft", "an"]` and omit "sie morgen". In English "She gave the job up", mark `["gave", "up"]`. Do not include a locative or directional preposition that starts a free prepositional phrase, such as "an" in "Er ruft an der Ecke".
2. **Idioms and set expressions.** Include figurative or frozen multi-word expressions whose meaning is not literal or whose form is fixed. Examples are "break the ice", "echo de menos", "of course", "por último", "må bra", and "на самом деле".
3. **Reflexive verbs where the pronoun changes or carries the meaning.** Include the reflexive pronoun when the verb cannot drop it or changes meaning with it. Examples are French "se rendre compte", Spanish "darse cuenta", Polish "bać się", and Swedish "känna sig". Do not include an ordinary passive or reciprocal pronoun when the verb keeps its literal meaning.
4. **Verbs with a required idiosyncratic preposition.** Include the preposition when removing or changing it breaks the meaning of the verb. Examples are Dutch "berust op", Swedish "beror på", and English "look after". Do not include an ordinary free prepositional phrase such as "walk in the park".
5. **Light-verb constructions.** Include a verb-plus-noun pair only when the meaning sits in the pair as a fixed unit. Examples are Spanish "tener hambre" and "dar miedo", French "faire attention", and English "take place" and "pay attention". Do not include transparent verb-object pairs such as "apply a filter", "make comments", or "caused deaths".
6. **Articles.** Never attach a leading or outer article to a phrase. Leave "the stump" unmarked, mark Dutch "het pad geëffend" as `["pad", "geëffend"]`, and mark Portuguese "o papo furado" as `["papo", "furado"]`. Keep an internal article only when it is frozen inside a phrase of three or more words, such as "break the ice", "à la fois", or "de vez en cuando".
7. **Helper verbs, negation, and ordinary pronouns.** Never include modal or tense auxiliaries ("should do", "have eaten", "habe gegessen"), ordinary negation ("ne ... pas", "do not"), or free subject and object pronouns ("lo veo", "she told him"). Sentence-level meaning belongs to #211, not to fixed-phrase highlights.
8. **Multi-word names and technical compounds.** Include multi-word proper names ("New York", "Van der Schans", "United Nations") and tag them with type `name` so PARSEME evaluations can toggle them off. Exclude compositional domain or technical noun phrases ("conflits familiaux", "tratados internacionais", "taxa de desemprego") whose meaning follows directly from their parts.
9. **Surface book tokens and discontinuous spans.** Always index real surface words as they appear in a book. Keep contractions such as French "au" and "du", Portuguese "ao" and "do", German "im" and "zum", and Spanish "al" and "del" as whole single tokens. For discontinuous phrases, return only the phrase tokens and never the words sitting between them.

## Per-language calibration examples

Each table lists positive examples to mark and lookalike traps to leave unmarked. Discontinuous examples omit the intervening words.

### English (`en`)

| Example sentence                    | Label                 | Type            | Why                                                    |
| ----------------------------------- | --------------------- | --------------- | ------------------------------------------------------ |
| She gave the old job up.            | `gave`, `up`          | `separable`     | Discontinuous phrasal verb with a non-literal meaning. |
| He tried to break the ice.          | `break`, `the`, `ice` | `idiom`         | Figurative idiom with a frozen internal article.       |
| Please look after the cat.          | `look`, `after`       | `prepositional` | The preposition fixes the meaning "care for".          |
| The match will take place tomorrow. | `take`, `place`       | `lvc`           | Fixed light-verb construction meaning "happen".        |
| She should do her homework.         | none                  | trap            | Modal helper verb "should" is ordinary grammar.        |
| She walked in the park.             | none                  | trap            | Literal verb plus free locative phrase.                |

### Spanish (`es`)

| Example sentence                      | Label                                  | Type               | Why                                                      |
| ------------------------------------- | -------------------------------------- | ------------------ | -------------------------------------------------------- |
| Echo de menos a mi madre.             | `Echo`, `de`, `menos`                  | `idiom`            | Fixed expression meaning "I miss".                       |
| Por fin se dio cuenta del error.      | `Por`, `fin` and `se`, `dio`, `cuenta` | `set`, `reflexive` | Set adverbial phrase and fixed reflexive idiom.          |
| El niño tiene hambre.                 | `tiene`, `hambre`                      | `lvc`              | Fixed light-verb construction meaning "is hungry".       |
| Lo veo de vez en cuando.              | `de`, `vez`, `en`, `cuando`            | `set`              | Fixed time phrase. Exclude the free object pronoun "Lo". |
| Lo veo todos los días por la ventana. | none                                   | trap               | Free pronoun "Lo" and literal phrase "por la ventana".   |
| Él debería salir temprano.            | none                                   | trap               | Helper verb "debería" is ordinary grammar.               |

### Catalan (`ca`)

| Example sentence                      | Label            | Type        | Why                                                                                              |
| ------------------------------------- | ---------------- | ----------- | ------------------------------------------------------------------------------------------------ |
| Finalment es va adonar de la veritat. | `es`, `adonar`   | `reflexive` | Inherently reflexive verb. Exclude the periphrastic past auxiliary "va".                         |
| Tinc ganes de sortir.                 | `Tinc`, `ganes`  | `lvc`       | Fixed expression meaning "I feel like".                                                          |
| Em fa molta il·lusió venir.           | `fa`, `il·lusió` | `lvc`       | Fixed light-verb idiom meaning "excites me". Exclude the free pronoun "Em" and modifier "molta". |
| De vegades plou al vespre.            | `De`, `vegades`  | `set`       | Fixed adverbial expression meaning "sometimes".                                                  |
| Camina per la platja cada matí.       | none             | trap        | Literal verb plus free locative phrase.                                                          |
| Ha menjat la poma.                    | none             | trap        | Auxiliary "Ha" and outer article "la" are ordinary grammar.                                      |

### French (`fr`)

| Example sentence                        | Label                   | Type        | Why                                                                       |
| --------------------------------------- | ----------------------- | ----------- | ------------------------------------------------------------------------- |
| Il s'est vite rendu compte du problème. | `s'`, `rendu`, `compte` | `reflexive` | Discontinuous reflexive idiom. Exclude auxiliary "est" and adverb "vite". |
| Cette remarque a trait au budget.       | `a`, `trait`, `au`      | `idiom`     | Fixed expression meaning "relates to". Keep "au" as one surface token.    |
| Elle avance petit à petit.              | `petit`, `à`, `petit`   | `set`       | Fixed adverbial phrase meaning "gradually".                               |
| Fais attention en traversant.           | `Fais`, `attention`     | `lvc`       | Fixed light-verb construction meaning "be careful".                       |
| Il ne vient pas demain.                 | none                    | trap        | Ordinary negation "ne ... pas" belongs to #211.                           |
| Les conflits familiaux augmentent.      | none                    | trap        | Compositional domain noun phrase, not a fixed phrase.                     |

### German (`de`)

| Example sentence                   | Label                      | Type            | Why                                                                 |
| ---------------------------------- | -------------------------- | --------------- | ------------------------------------------------------------------- |
| Er ruft sie morgen an.             | `ruft`, `an`               | `separable`     | Separable verb. Omit the intervening words "sie morgen".            |
| Ich freue mich auf den Sommer.     | `freue`, `mich`, `auf`     | `reflexive`     | Reflexive verb with its required preposition.                       |
| Es geht um eine wichtige Frage.    | `geht`, `um`               | `prepositional` | Fixed verb-plus-preposition pattern meaning "is about".             |
| Sie hat im Grunde genommen recht.  | `im`, `Grunde`, `genommen` | `set`           | Set expression with fused contraction "im" as one token.            |
| Er ruft an der Ecke nach dem Hund. | none                       | trap            | "an der Ecke" is a free location phrase, not separable "anrufen".   |
| Er hat das Buch gelesen.           | none                       | trap            | Tense auxiliary "hat" and outer article "das" are ordinary grammar. |

### Italian (`it`)

| Example sentence                  | Label                                       | Type               | Why                                                                                     |
| --------------------------------- | ------------------------------------------- | ------------------ | --------------------------------------------------------------------------------------- |
| Non me ne rendo conto.            | `me`, `ne`, `rendo`, `conto`                | `idiom`            | Fixed expression meaning "I realize". Exclude negation "Non".                           |
| D'un tratto si è messo a piovere. | `D'`, `un`, `tratto` and `si`, `messo`, `a` | `set`, `reflexive` | Set phrase meaning "suddenly" and fixed inchoative construction. Exclude auxiliary "è". |
| Ha preso in giro suo fratello.    | `preso`, `in`, `giro`                       | `idiom`            | Figurative idiom meaning "made fun of". Exclude auxiliary "Ha".                         |
| Questa scelta ha senso.           | `ha`, `senso`                               | `lvc`              | Fixed expression meaning "makes sense".                                                 |
| Mangia una mela rossa.            | none                                        | trap               | Literal verb, article, and compositional noun phrase.                                   |
| Dovrebbe partire presto.          | none                                        | trap               | Modal helper verb "Dovrebbe" is ordinary grammar.                                       |

### Portuguese (`pt`)

| Example sentence                    | Label                  | Type        | Why                                                                                         |
| ----------------------------------- | ---------------------- | ----------- | ------------------------------------------------------------------------------------------- |
| Ele se deu conta tarde demais.      | `se`, `deu`, `conta`   | `reflexive` | Fixed reflexive idiom meaning "realized".                                                   |
| Por último, feche a porta.          | `Por`, `último`        | `set`       | Fixed discourse expression meaning "finally".                                               |
| A decisão entra em vigor amanhã.    | `entra`, `em`, `vigor` | `lvc`       | Fixed expression meaning "takes effect".                                                    |
| Eles se encontraram ao acaso.       | `ao`, `acaso`          | `set`       | Set phrase meaning "by chance". Keep "ao" as one surface token and exclude reciprocal "se". |
| Ela lavou as mãos antes do jantar.  | none                   | trap        | Literal verb-object phrase and free time phrase.                                            |
| Os tratados internacionais mudaram. | none                   | trap        | Compositional domain noun phrase, not an idiom.                                             |

### Dutch (`nl`)

| Example sentence                 | Label             | Type            | Why                                                               |
| -------------------------------- | ----------------- | --------------- | ----------------------------------------------------------------- |
| Hij belde haar gisteren op.      | `belde`, `op`     | `separable`     | Separable verb "opbellen". Omit "haar gisteren".                  |
| De plannen berusten op een fout. | `berusten`, `op`  | `prepositional` | The verb requires "op" for this meaning.                          |
| Zij heeft het pad geëffend.      | `pad`, `geëffend` | `idiom`         | Idiom without the outer article "het". Exclude auxiliary "heeft". |
| Na afloop gingen we naar huis.   | `Na`, `afloop`    | `set`           | Fixed adverbial expression meaning "afterwards".                  |
| De kat sprong op de tafel.       | none              | trap            | Literal verb plus free location phrase "op de tafel".             |
| Ze moet vroeg vertrekken.        | none              | trap            | Modal helper verb "moet" is ordinary grammar.                     |

### Polish (`pl`)

| Example sentence                  | Label                                         | Type           | Why                                                          |
| --------------------------------- | --------------------------------------------- | -------------- | ------------------------------------------------------------ |
| Dziecko boi się ciemności.        | `boi`, `się`                                  | `reflexive`    | Inherently reflexive verb "bać się".                         |
| Na pewno przyjdę jutro.           | `Na`, `pewno`                                 | `set`          | Fixed adverbial expression meaning "for sure".               |
| W końcu wziął się w garść.        | `W`, `końcu` and `wziął`, `się`, `w`, `garść` | `set`, `idiom` | Set phrase "finally" and idiom "pulled himself together".    |
| Zawsze zwraca uwagę na szczegóły. | `zwraca`, `uwagę`, `na`                       | `lvc`          | Fixed light-verb construction meaning "pays attention to".   |
| Oni spotkali się w parku.         | none                                          | trap           | Reciprocal "się" keeps the literal meaning "met each other". |
| Muszę kupić nowy rower.           | none                                          | trap           | Modal verb "Muszę" and literal noun phrase.                  |

### Swedish (`sv`)

| Example sentence              | Label           | Type            | Why                                                        |
| ----------------------------- | --------------- | --------------- | ---------------------------------------------------------- |
| Jag hoppas att du mår bra.    | `mår`, `bra`    | `set`           | Fixed everyday expression meaning "are doing well".        |
| Det beror helt på vädret.     | `beror`, `på`   | `prepositional` | Discontinuous verb with required preposition. Omit "helt". |
| Hon stängde snabbt av lampan. | `stängde`, `av` | `separable`     | Verb-particle construction. Omit "snabbt".                 |
| Hon kände sig lugn hemma.     | `kände`, `sig`  | `reflexive`     | Reflexive verb meaning "felt".                             |
| Paketet skickades ut i går.   | none            | trap            | Literal directional combination "was sent out".            |
| Jag ska läsa boken.           | none            | trap            | Auxiliary "ska" is ordinary grammar.                       |

### Russian (`ru`)

| Example sentence                       | Label                        | Type  | Why                                                                                  |
| -------------------------------------- | ---------------------------- | ----- | ------------------------------------------------------------------------------------ |
| На самом деле он прав.                 | `На`, `самом`, `деле`        | `set` | Fixed expression meaning "actually".                                                 |
| Она сразу обратила внимание на ошибку. | `обратила`, `внимание`, `на` | `lvc` | Fixed light-verb construction meaning "paid attention to". Omit "сразу".             |
| Он в конце концов согласился.          | `в`, `конце`, `концов`       | `set` | Fixed adverbial phrase meaning "in the end".                                         |
| Ребёнок боится темноты.                | none                         | trap  | Single-word reflexive verb. Leave unmarked because a phrase needs two or more words. |
| Она не читала этой книги.              | none                         | trap  | Negation with genitive case belongs to #211, not fixed phrases.                      |
| Мы гуляли в старом парке.              | none                         | trap  | Literal verb plus free location phrase.                                              |

### Ukrainian (`uk`)

| Example sentence                       | Label                    | Type    | Why                                                                        |
| -------------------------------------- | ------------------------ | ------- | -------------------------------------------------------------------------- |
| Насправді час від часу йде дощ.        | `час`, `від`, `часу`     | `set`   | Fixed expression meaning "from time to time".                              |
| Він нарешті звернув увагу на проблему. | `звернув`, `увагу`, `на` | `lvc`   | Fixed light-verb construction meaning "paid attention to". Omit "нарешті". |
| Хлопець цілий день бив байдики.        | `бив`, `байдики`         | `idiom` | Discontinuous idiom meaning "idled around". Omit "цілий день".             |
| Вони, зрештою, дійшли згоди.           | `дійшли`, `згоди`        | `lvc`   | Fixed expression meaning "reached an agreement".                           |
| Я не бачив цього фільму.               | none                     | trap    | Negation with genitive case belongs to #211.                               |
| Вона працює в новому офісі.            | none                     | trap    | Literal verb plus free location phrase.                                    |

## Teacher model output schema

Give each teacher model one sentence and its 1-based surface token list:

```text
Sentence: Er ruft sie morgen an.
Tokens: [1] Er [2] ruft [3] sie [4] morgen [5] an [6] .
```

Require valid JSON in this exact shape, with no extra keys or prose:

```json
{
  "phrases": [
    {
      "tokens": [2, 5],
      "type": "separable"
    }
  ]
}
```

Field constraints:

- `phrases` is an array. Return `{"phrases": []}` when the sentence contains no fixed phrase.
- `tokens` is a sorted array of unique 1-based integers from the input token list, with at least two indices.
- `type` is one of `separable`, `idiom`, `set`, `reflexive`, `prepositional`, `lvc`, or `name`.
- Never include punctuation tokens in `tokens`.
- Never invent or split surface tokens.
