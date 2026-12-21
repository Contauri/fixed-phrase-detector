// Quoted-word teacher prompt and calibration examples for all 12 AppLanguages.

export const ALLOWED_TYPES = ['separable', 'idiom', 'set', 'reflexive', 'prepositional', 'lvc', 'name'];

export const RESPONSE_SCHEMA = {
  type: 'json_schema',
  json_schema: {
    name: 'fixed_phrases_words',
    strict: true,
    schema: {
      type: 'object',
      properties: {
        phrases: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              words: { type: 'array', items: { type: 'string' } },
              type: { type: 'string', enum: ALLOWED_TYPES },
            },
            required: ['words', 'type'],
            additionalProperties: false,
          },
        },
      },
      required: ['phrases'],
      additionalProperties: false,
    },
  },
};

export const CORE_RULES = [
  'You are a careful linguist labelling fixed phrases for language learners.',
  '',
  'CORE TEST:',
  'Mark a group of two or more words in the sentence ONLY when those words together carry a meaning their parts do not carry alone, or when they always appear together as one set expression or multi-word proper name.',
  'When in doubt, leave it out. Precision matters far more than recall.',
  '',
  'BOUNDARY RULES (apply in order):',
  '1. Phrasal and separable verbs: include the verb and its required particle, even when other words sit between them (German "Er ruft sie morgen an" -> ["ruft","an"]). Do NOT include a free directional or locative preposition ("an der Ecke").',
  '2. Idioms and set expressions: figurative or frozen expressions ("break the ice", "echo de menos", "of course", "por último", "må bra", "на самом деле").',
  '3. Reflexive verbs: include the reflexive pronoun only when the verb cannot drop it or changes meaning with it. Exclude ordinary passive or reciprocal uses. Single-word reflexive verbs (such as Ukrainian -ся verbs) are one word, so leave them unmarked.',
  '4. Verbs with a required idiosyncratic preposition: include the preposition when removing or changing it breaks the verb meaning (Dutch "berust op", Swedish "beror på", English "look after"). Exclude ordinary free prepositional phrases ("walk in the park").',
  '5. Light-verb constructions: mark verb plus noun ONLY when the meaning sits in the pair as a fixed unit ("take place", "pay attention", "faire attention", "дійшли згоди", "pijn deed"). Exclude transparent literal verb-object pairs ("apply a filter", "make comments").',
  '6. Articles and outer determiners: NEVER attach a leading or outer article (Dutch "het pad geëffend" -> ["pad","geëffend"], Portuguese "o papo furado" -> ["papo","furado"]). Keep an internal article only when frozen inside a phrase of three or more words ("break the ice", "à la fois").',
  '7. Helper verbs, negation, and ordinary pronouns: NEVER include modal or tense auxiliaries ("should do", "have eaten", "heeft", "had", "was", "va" in Catalan past), negation ("ne ... pas", "не"), or free subject and object pronouns.',
  '8. Multi-word proper names vs technical compounds: include multi-word proper names ("New York", "Van der Schans", "Верховна Рада") with type "name". Exclude compositional domain, political, or legal noun phrases ("conflits familiaux", "tratados internacionais", "народний депутат", "комплексні зміни").',
  '9. Never mark ordinary time or place prepositional phrases (such as "tijdens het toernooi", "na de wedstrijd", "in de 68ste minuut"), ordinary adverb+adjective pairs (such as "heel moeilijk"), or free modifier phrases.',
  '10. Output exact surface words as spelled in the sentence, in sentence order. For discontinuous phrases, list ONLY the phrase words and omit the words sitting between them. Return at least two words per phrase.',
];

const LANGUAGE_HEADERS = {
  en: 'ENGLISH CALIBRATION EXAMPLES:',
  es: 'SPANISH CALIBRATION EXAMPLES:',
  ca: 'CATALAN CALIBRATION EXAMPLES:',
  fr: 'FRENCH CALIBRATION EXAMPLES:',
  de: 'GERMAN CALIBRATION EXAMPLES:',
  it: 'ITALIAN CALIBRATION EXAMPLES:',
  pt: 'PORTUGUESE CALIBRATION EXAMPLES:',
  nl: 'DUTCH CALIBRATION EXAMPLES:',
  pl: 'POLISH CALIBRATION EXAMPLES:',
  sv: 'SWEDISH CALIBRATION EXAMPLES:',
  ru: 'RUSSIAN CALIBRATION EXAMPLES:',
  uk: 'UKRAINIAN CALIBRATION EXAMPLES:',
};

export const CALIBRATION_EXAMPLES = {
  en: [
    { sentence: 'She finally worked out the problem.', expected: [{ words: ['worked', 'out'], type: 'separable' }] },
    {
      sentence: 'He looks after his younger sister.',
      expected: [{ words: ['looks', 'after'], type: 'prepositional' }],
    },
    { sentence: 'They took part in the charity run.', expected: [{ words: ['took', 'part'], type: 'lvc' }] },
    {
      sentence: 'At the start, we broke the ice with a joke.',
      expected: [{ words: ['broke', 'the', 'ice'], type: 'idiom' }],
    },
    {
      sentence: 'Of course, New York was crowded in July.',
      expected: [
        { words: ['Of', 'course'], type: 'set' },
        { words: ['New', 'York'], type: 'name' },
      ],
    },
    { sentence: 'She walked in the park this morning.', expected: [] },
    { sentence: 'You should read the report carefully.', expected: [] },
  ],
  es: [
    { sentence: 'Al final se dio cuenta del error.', expected: [{ words: ['se', 'dio', 'cuenta'], type: 'idiom' }] },
    { sentence: 'Te echo de menos cada verano.', expected: [{ words: ['echo', 'de', 'menos'], type: 'idiom' }] },
    { sentence: 'No tengo ganas de salir hoy.', expected: [{ words: ['tengo', 'ganas'], type: 'lvc' }] },
    {
      sentence: 'El acuerdo depende de la firma final.',
      expected: [{ words: ['depende', 'de'], type: 'prepositional' }],
    },
    {
      sentence: 'Por último, viajamos a Buenos Aires.',
      expected: [
        { words: ['Por', 'último'], type: 'set' },
        { words: ['Buenos', 'Aires'], type: 'name' },
      ],
    },
    { sentence: 'Camina por el parque todas las tardes.', expected: [] },
    { sentence: 'Los tratados internacionales requieren mucho tiempo.', expected: [] },
  ],
  ca: [
    { sentence: 'Finalment es va adonar de la veritat.', expected: [{ words: ['es', 'adonar'], type: 'reflexive' }] },
    { sentence: 'Tinc ganes de sortir.', expected: [{ words: ['Tinc', 'ganes'], type: 'lvc' }] },
    { sentence: 'Em fa molta il·lusió venir.', expected: [{ words: ['fa', 'il·lusió'], type: 'lvc' }] },
    { sentence: 'De vegades plou al vespre.', expected: [{ words: ['De', 'vegades'], type: 'set' }] },
    { sentence: 'Camina per la platja cada matí.', expected: [] },
    { sentence: 'Ha menjat la poma.', expected: [] },
  ],
  fr: [
    {
      sentence: 'Il a fait attention pendant tout le trajet.',
      expected: [{ words: ['fait', 'attention'], type: 'lvc' }],
    },
    {
      sentence: 'Elle se souvient encore de cette chanson.',
      expected: [{ words: ['se', 'souvient'], type: 'reflexive' }],
    },
    {
      sentence: 'Nous devons compter sur votre aide.',
      expected: [{ words: ['compter', 'sur'], type: 'prepositional' }],
    },
    { sentence: 'Ils ont parlé tout à fait calmement.', expected: [{ words: ['tout', 'à', 'fait'], type: 'set' }] },
    { sentence: 'À la fois, le projet reste à Paris.', expected: [{ words: ['À', 'la', 'fois'], type: 'set' }] },
    { sentence: 'Les conflits familiaux durent parfois longtemps.', expected: [] },
    { sentence: 'Nous ne voulons pas partir demain.', expected: [] },
  ],
  de: [
    { sentence: 'Er ruft sie morgen früh an.', expected: [{ words: ['ruft', 'an'], type: 'separable' }] },
    { sentence: 'Die Regel hängt von der Lage ab.', expected: [{ words: ['hängt', 'ab'], type: 'separable' }] },
    {
      sentence: 'Sie hat sich auf das Ergebnis gefreut.',
      expected: [{ words: ['sich', 'gefreut'], type: 'reflexive' }],
    },
    { sentence: 'Wir legen großen Wert auf Klarheit.', expected: [{ words: ['legen', 'Wert', 'auf'], type: 'lvc' }] },
    {
      sentence: 'Im Grunde hat er das Eis gebrochen.',
      expected: [
        { words: ['Im', 'Grunde'], type: 'set' },
        { words: ['Eis', 'gebrochen'], type: 'idiom' },
      ],
    },
    { sentence: 'Der Hund liegt unter dem Tisch.', expected: [] },
    { sentence: 'Wir sollten morgen sehr früh aufstehen.', expected: [] },
  ],
  it: [
    {
      sentence: 'Non mi sono ancora reso conto dell errore.',
      expected: [{ words: ['mi', 'reso', 'conto'], type: 'idiom' }],
    },
    {
      sentence: 'Alla fine ha fatto finta di niente.',
      expected: [
        { words: ['Alla', 'fine'], type: 'set' },
        { words: ['fatto', 'finta'], type: 'lvc' },
      ],
    },
    {
      sentence: 'La scelta dipende da molti fattori.',
      expected: [{ words: ['dipende', 'da'], type: 'prepositional' }],
    },
    { sentence: 'Ha bisogno di riposare molto.', expected: [{ words: ['Ha', 'bisogno'], type: 'lvc' }] },
    { sentence: 'Di solito lavoro da Milano.', expected: [{ words: ['Di', 'solito'], type: 'set' }] },
    { sentence: 'Il treno parte dal binario tre.', expected: [] },
    { sentence: 'I diritti civili restano molto importanti.', expected: [] },
  ],
  pt: [
    { sentence: 'No fim, ele deu conta do recado.', expected: [{ words: ['deu', 'conta'], type: 'lvc' }] },
    { sentence: 'A reunião vai dar lugar a um debate.', expected: [{ words: ['dar', 'lugar'], type: 'lvc' }] },
    {
      sentence: 'A decisão depende da equipe inteira.',
      expected: [{ words: ['depende', 'da'], type: 'prepositional' }],
    },
    { sentence: 'Ela se queixou do barulho à noite.', expected: [{ words: ['se', 'queixou'], type: 'reflexive' }] },
    {
      sentence: 'Por outro lado, São Paulo cresceu rápido.',
      expected: [
        { words: ['Por', 'outro', 'lado'], type: 'set' },
        { words: ['São', 'Paulo'], type: 'name' },
      ],
    },
    { sentence: 'Os tratados internacionais mudaram o comércio.', expected: [] },
    { sentence: 'Ele leu o livro ontem na biblioteca.', expected: [] },
  ],
  nl: [
    { sentence: 'Hij belde haar gisteren op.', expected: [{ words: ['belde', 'op'], type: 'separable' }] },
    { sentence: 'De plannen berusten op een fout.', expected: [{ words: ['berusten', 'op'], type: 'prepositional' }] },
    { sentence: 'Zij heeft het pad geëffend.', expected: [{ words: ['pad', 'geëffend'], type: 'idiom' }] },
    { sentence: 'Na afloop gingen we naar huis.', expected: [{ words: ['Na', 'afloop'], type: 'set' }] },
    {
      sentence: 'Van der Schans hield zich tijdens het toernooi kranig.',
      expected: [
        { words: ['Van', 'der', 'Schans'], type: 'name' },
        { words: ['hield', 'zich', 'kranig'], type: 'idiom' },
      ],
    },
    { sentence: 'De kat sprong op de tafel.', expected: [] },
    { sentence: 'Ze moet heel vroeg vertrekken.', expected: [] },
    { sentence: 'Het was heel moeilijk tijdens de wedstrijd.', expected: [] },
  ],
  pl: [
    {
      sentence: 'W końcu doszli do porozumienia.',
      expected: [
        { words: ['W', 'końcu'], type: 'set' },
        { words: ['doszli', 'do', 'porozumienia'], type: 'lvc' },
      ],
    },
    { sentence: 'Zwrócił uwagę na ważny szczegół.', expected: [{ words: ['Zwrócił', 'uwagę', 'na'], type: 'lvc' }] },
    { sentence: 'Na pewno przyjdzie przed wieczorem.', expected: [{ words: ['Na', 'pewno'], type: 'set' }] },
    { sentence: 'Wszystko zależy od decyzji zarządu.', expected: [{ words: ['zależy', 'od'], type: 'prepositional' }] },
    { sentence: 'Mówiąc szczerze, nie miał racji.', expected: [{ words: ['miał', 'racji'], type: 'lvc' }] },
    { sentence: 'Siedziała przy stole w kuchni.', expected: [] },
    { sentence: 'Nowa ustawa podatkowa budzi wiele pytań.', expected: [] },
  ],
  sv: [
    { sentence: 'Hon tyckte om den nya boken.', expected: [{ words: ['tyckte', 'om'], type: 'separable' }] },
    { sentence: 'Resultatet beror på vädret i dag.', expected: [{ words: ['beror', 'på'], type: 'prepositional' }] },
    { sentence: 'Vi slog upp ordet i ordlistan.', expected: [{ words: ['slog', 'upp'], type: 'separable' }] },
    { sentence: 'Efter en stund tog de sig samman.', expected: [{ words: ['tog', 'sig', 'samman'], type: 'idiom' }] },
    {
      sentence: 'Till slut kom de till rätta i Göteborg.',
      expected: [
        { words: ['Till', 'slut'], type: 'set' },
        { words: ['kom', 'till', 'rätta'], type: 'idiom' },
      ],
    },
    { sentence: 'Vi gick i parken efter middagen.', expected: [] },
    { sentence: 'Hon måste skriva ett långt brev.', expected: [] },
  ],
  ru: [
    {
      sentence: 'На самом деле он принял участие в конкурсе.',
      expected: [
        { words: ['На', 'самом', 'деле'], type: 'set' },
        { words: ['принял', 'участие'], type: 'lvc' },
      ],
    },
    {
      sentence: 'Она сразу обратила внимание на ошибку.',
      expected: [{ words: ['обратила', 'внимание', 'на'], type: 'lvc' }],
    },
    { sentence: 'Время от времени мы ходим в театр.', expected: [{ words: ['Время', 'от', 'времени'], type: 'set' }] },
    { sentence: 'Они наконец пришли к согласию.', expected: [{ words: ['пришли', 'к', 'согласию'], type: 'lvc' }] },
    {
      sentence: 'В конце концов мы доехали до Санкт-Петербурга.',
      expected: [{ words: ['В', 'конце', 'концов'], type: 'set' }],
    },
    { sentence: 'Он долго смотрел в окно вечером.', expected: [] },
    { sentence: 'Новый федеральный закон вызвал споры.', expected: [] },
  ],
  uk: [
    { sentence: 'Насправді час від часу йде дощ.', expected: [{ words: ['час', 'від', 'часу'], type: 'set' }] },
    {
      sentence: 'Він нарешті звернув увагу на проблему.',
      expected: [{ words: ['звернув', 'увагу', 'на'], type: 'lvc' }],
    },
    { sentence: 'Хлопець цілий день бив байдики.', expected: [{ words: ['бив', 'байдики'], type: 'idiom' }] },
    { sentence: 'Вони, зрештою, дійшли згоди.', expected: [{ words: ['дійшли', 'згоди'], type: 'lvc' }] },
    { sentence: 'Я не бачив цього фільму.', expected: [] },
    { sentence: 'Вона працює в новому офісі.', expected: [] },
  ],
};

export function buildSystemPrompt(lang) {
  const header = LANGUAGE_HEADERS[lang];
  const examples = CALIBRATION_EXAMPLES[lang];
  if (!header || !examples) {
    throw new Error(`Missing calibration prompt for language: ${lang}`);
  }
  const formatted = examples.map((ex) => `- "${ex.sentence}" -> ${JSON.stringify({ phrases: ex.expected })}`);
  return [
    ...CORE_RULES,
    '',
    header,
    ...formatted,
    '',
    'Return ONLY valid JSON with no extra text: {"phrases":[{"words":["...","..."],"type":"..."}]}. Return {"phrases":[]} if there are none.',
  ].join('\n');
}

export function buildUserPrompt(sent) {
  return `Sentence: ${sent.text}`;
}
