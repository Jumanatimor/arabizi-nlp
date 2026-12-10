# Noise clusters after cleaning (1-in-20 sample, 254,245 lines)

|                                                                        |   lines |     target_chars |   % lines |   % target chars |
|:-----------------------------------------------------------------------|--------:|-----------------:|----------:|-----------------:|
| (clean: no cluster)                                                    |  226405 |      3.94675e+07 |     89.05 |            86.11 |
| MSA/Buckwalter-style romanization (al-, alHmD)                         |    9024 |      2.34693e+06 |      3.55 |             5.12 |
| no Arabizi digit letters at all (>=4 words) [informational, not noise] |    6415 | 212363           |      2.52 |             0.46 |
| letter repeated 3+ (elongation)                                        |    5982 |      1.789e+06   |      2.35 |             3.9  |
| very short line (<=2 words)                                            |    3195 |  39089           |      1.26 |             0.09 |
| very long line (>1000 chars)                                           |    1969 |      2.24952e+06 |      0.77 |             4.91 |
| low skeleton similarity (<0.3): target likely not a transliteration    |    1033 |  52647           |      0.41 |             0.11 |
| length ratio outside 0.5-1.3                                           |     606 | 113824           |      0.24 |             0.25 |
| code / formula-like symbols                                            |     513 |  76585           |      0.2  |             0.17 |
| mostly numbers                                                         |     453 |   8483           |      0.18 |             0.02 |
| laughter (haha/hhhh)                                                   |     241 |  39451           |      0.09 |             0.09 |
| URL / e-mail                                                           |     220 |  51285           |      0.09 |             0.11 |

## no Arabizi digit letters at all (>=4 words) [informational, not noise]

- `58:0`  
  F: - -kol el-keyasat feha shak.  
  E: - -كل القياسات فيها شك.
- `59:6`  
  F: - awra'9 llmosharkeen bel'engleze w el'esbany  
  E: - أوراق للمشاركين بالإنجليزي والإسباني
- `81:15`  
  F: ensha' makhtat le'ershad tanzemek  
  E: إنشاء مخطط لتوجيه تنظيمك
- `292:6`  
  F: ehtem be serir el asparagoos  
  E: اهتم بسرير الهليون
- `357:14`  
  F: 1. masged seydnawy elkoobra fe sidi ghazi, kfar eldawwar, elbehera.  
  E: ١. مسجد صيدناوي الكبرى في سيدي غازي، كفر الدوار، البحيرة.
- `475:5`  
  F: - ezay betetshagel fe Spring?  
  E: - إزاي بتشتغل في سبرينج؟
- `497:5`  
  F: - Tanzeem el-raghba el-jinsya  
  E: - تنظيم الرغبة الجنسية
- `633:17`  
  F: - mastara aw shreet keyas  
  E: - مسطرة أو شريط قياس

## low skeleton similarity (<0.3): target likely not a transliteration

- `58:40`  
  F: g) 5 x 10^5 kg  
  E: ج) ٥ × ١٠٥ كجم
- `208:18`  
  F: Motawafeer bas be 16.95$  
  E: متاح فقط بسعر ١٦.٩٥ دولارًا
- `266:10`  
  F: bram'6et el'3'6ab  
  E: برمجة الألعاب
- `1509:3`  
  F: 1. nodh'm mo2ayad  
  E: ١. نموذج مقيد
- `2033:6`  
  F: 16 may 2012  
  E: ١٦ مايو ٢٠١٢
- `3436:11`  
  F: |2'6er t3'dyl:||07. 3'anwn el awel 2014 18:12|  
  E: |آخر تعديل:||٠٧. يناير ٢٠١٤ ١٨:١٢|
- `4337:8`  
  F: ezay byet3'amel gez deksa?  
  E: ازاي بيشتغل
- `4410:21`  
  F: aw  
  E: أو

## MSA/Buckwalter-style romanization (al-, alHmD)

- `73:2`  
  F: 2anat 3al YouTube 7awelt tegaub 3al so2al dah, wenfakh fo23at fe gaw darajat 7aratetoh 4- Fahrenheit (20- Celsius).  
  E: قناة على يوتيوب حاولت تجاوب على السؤال ده، ونفخ فقاعات في جو درجة حرارته ٤- فهرنهايت (٢٠- سيليزيوس).
- `202:a16`  
  F: lma aryely ghyr altjarb wsma7 llnas fy 3 magm3at 2nhom ymz2w nsf alwra2a aw alwra2a klha, wfy al'akhr ydf3w lnfshm mn tbak mlyan flws, alghsh fdl bnfs almwst kman.  
  E: لما أرييلي غير التجربة وسمح للناس في ٣ مجموعات إنهم يمزقوا نصف الورقة أو الورقة كلها، وفي الآخر يدفعوا لنفسهم من طبق مليان فلوس، الغش فضل بنفس المتوسط كمان.
- `278:1`  
  F: mafesh tageer mal7ooz fe taweze3 3ashba M. Pyrenees men wa2t Atlas 1962. fe 2eerlanda, wade7 enaha betkoon aselya bs fe menta2a elBurren (Scannell we Synnott, 1987).  
  E: مفيش تغيير ملحوظ في توزيع عشبة م. بيرينيس من وقت أطلس ١٩٦٢. في أيرلندا، واضح إنها بتكون أصلية بس في منطقة البورين (سكانيل وسينوت، ١٩٨٧).
- `449:1`  
  F: qalt 'edarat alghza2 wAldwA2 yawm alkhamys 'an al3lAj bal'2sh3a2 sys3d 'ayDan 3la bqA2 al5dhrwat alwrqya lfrt '25'r wmn7ha 3mr '25'r 3la alrfwf llttjAr wAlmsthlkyn.  
  E: قالت إدارة الغذاء والدواء يوم الخميس أن العلاج بالإشعاع سيساعد أيضًا على بقاء الخضروات الورقية لفترة أطول ومنحها عمرًا أطول على الرفوف للتجار والمستهلكين.
- `449:21`  
  F: ydb 'an ytlb mn almzar3yn al7fAz 3la khtA mktoba lslAma al'25'Am, wyjb 'an tD  
  E: يجب أن يُطلب من المزارعين الحفاظ على خطة مكتوبة لسلامة الأغذية، وينبغي لإدارة الغذاء والدواء وضع معايير موحدة لتلك الخطط وتفتيشها بشكل روتيني، وفقًا لما ذكرته مجموعة الدعوة غير الربحية في بيان لها.
- `522:0`  
  F: dersa 3n ta'ther sokariat alnada almnzly 3la 3mr zabat alba3'od w 2draha 3la altayaran w alhdam m2abel sokariat alra7e2 alzahry /  
  E: دراسة عن تأثير سكريات الندى المنزلي على عمر ذبابة البعوض و قدرتها على الطيران و الهضم مقابل سكريات الرحيق الزهري /
- `528:25`  
  F: altwl walwzn: a=0.00955 (0.00522 - 0.01748), b=3.20 (3.04 - 3.36), balsm altwl alkly, bna2 3la tqdyrat lhnw3 wal3a2lt (t7t) alfr3yh (almsdr 93245  
  E: الطول والوزن: أ=٠.٠٠٩٥٥ (٠.٠٠٥٢٢ - ٠.٠١٧٤٨)، ب=٣.٢٠ (٣.٠٤ - ٣.٣٦)، بالسم الطول الكلي، بناءً على تقديرات لهذا النوع والعائلة (تحت) الفرعية (المصدر ٩٣٢٤٥
- `661:a0`  
  F: 7waly 6500 3odw mn nqaba 3mal alsl mDrabyn fy 15 msfa fy an7a2 albld. fw2, 3mal fy msfa tyswrw fy karswn.  
  E: حوالي ٦٥٠٠ عضو من نقابة عمال الصلب مضربين في ١٥ مصفاة في أنحاء البلد. فوق، عمال في مصفاة تيسورو في كارسون.

## length ratio outside 0.5-1.3

- `220:12`  
  F: Hatta el wa2t dah, barnamaj tabadel el 7akn fe Colorado mawgooda bshakl ra2eesi 3ala tol el gabha el amamia, ma3 wogood barnamaj tany fe Grand Junction 3ala el mon7'ad el ghar  
  E: حتى الآن، برامج تبادل الحقن في كولورادو موجودة بشكل رئيسي على طول الجبهة الأمامية، مع وجود برنامج آخر في جراند جنكشن على المنحدر الغربي للولاية. ومع ذلك، ليس من غير المألوف أن تجذب هذه البرامج أشخاص من المناطق الريفية، والتي تفتقر إلى برامج تبادل الحقن الخاصة بها. مقاطعة بروورز، على السهول الشرقية لكولورادو، بتدرس كمان بشكل أولي موضوع تبادل الحقن، لكنها في مرحلة مبكرة مشابهة للجهود في الوادي. قال أندرو هيكوك، مدير خدمات الوقاية لمشروع الإيدز في كولورادو: "أي نوع من برامج تقليل الضرر اللي هتتكلم عنه في أي مكان هيحتاج بعض الإبداع والمرونة عشان تبدأ الأمور في العمل".
- `449:21`  
  F: ydb 'an ytlb mn almzar3yn al7fAz 3la khtA mktoba lslAma al'25'Am, wyjb 'an tD  
  E: يجب أن يُطلب من المزارعين الحفاظ على خطة مكتوبة لسلامة الأغذية، وينبغي لإدارة الغذاء والدواء وضع معايير موحدة لتلك الخطط وتفتيشها بشكل روتيني، وفقًا لما ذكرته مجموعة الدعوة غير الربحية في بيان لها.
- `1020:1`  
  F: Byanat elwathika  
  E: بيانات
- `2020:19`  
  F: el eether w betetnafaso 3ala el markez el tany w m  
  E: الإيثر و بيتنافسوا على المركز التاني و محللين كتير بيتوقعوا إن ريبل هتتفوق على الإيثر قبل نهاية ٢٠١٨.
- `3746:0`  
  F: daelware, oklahoma  
  E: مقاطعة ديلاوير، أوكلاهوما
- `3969:10`  
  F: © 2011 Markaz Maryland el tibi el game3y. Kol el 7o2o2 mahfoza.  
  E: © ٢٠١١ مَرْكَزْ مَارِيلَانْدْ الْطِّبِّيْ الْجَامِعِيْ. كُلْ الْحُقُوقْ مَحْفُوظَةْ.
- `4337:8`  
  F: ezay byet3'amel gez deksa?  
  E: ازاي بيشتغل
- `5305:7`  
  F: - Emsek kel 2eshas el-warg el-mefroom fe akees plastik shafafa 3ashan tetgama3 men 3'eer marakez e3ada tadoer tegareyya.  
  E: افصل الورق المفروم عن الكرتون وورق المكتب والجرايد.

## URL / e-mail

- `237:1`  
  F: tm nshor haza el ma9al aslan 3la maw9e3 yorasia net.org fe 24 nwfmbr 2015.  
  E: تم نشر هذا المقال أصلاً على موقع يوراسيا نت.أورج في ٢٤ نوفمبر ٢٠١٥.
- `3491:6`  
  F: a3raf aktar 3an shahada eltab elshor6y llkompyootr bema feeh shahadat eltab elshor6y llkompyootr 3br elenternet w elta7deeb 3ala AccuForensics.com.  
  E: اعرف أكتر عن شهادة الطب الشرعي للكمبيوتر بما في ذلك شهادات الطب الشرعي للكمبيوتر عبر الإنترنت والتدريب على أكركومبيوترفورنسيكس دوت كوم.
- `4639:4`  
  F: mawqe3 yorees.com bywfr m7twaah lekl wasayel el-2'elaam mganan. hnkoun shakreen lw te2dro tzkaroo yorees.com kmasdar ll-m7twa.  
  E: موقع يوريس.كوم بيوفر محتواه لكل وسائل الإعلام مجاناً. هنكون شاكرين لو تقدروا تذكروا يوريس.كوم كمصدر للمحتوى.
- `7007:2`  
  F: 7sb mawke3 ProFlowers.com, ma3na el tulib el asfar etghayar 3la mar el sneen. fel awal kan ma3nah "7ob bla amal", laken delwa2ty b2a mertabet aktar bel taf2ol wel bahga.  
  E: حسب موقع برو فلاورز دوت كوم، معنى التوليب الأصفر اتغير على مر السنين. في الأول كان معناه "حب بلا أمل"، لكن دلوقتي بقى مرتبط أكتر بالتفاؤل والبهجة.
- `8646:a15`  
  F: - aktab ping, we ba3deen aktab 3anwan el-IP betaa3 el-jihaz aw rab6 el-mawqe3 elly 3ayez tebengoh. Ehna hnestakhod Google.com kemisal ta7t.  
  E: - اكتب بينج، وبعدين اكتب عنوان الآي بي بتاع الجهاز أو رابط الموقع اللي عايز تبنجه.
- `9436:17`  
  F: "El 2otta elly betshaawer." Ramouz.com. 2023. Web. 31 Mars 2023.  
  E: "القطة اللي بتشاور." رموز.كوم. ٢٠٢٣. ويب. ٣١ مارس ٢٠٢٣.
- `21258:a4`  
  F: 3. covid-19 7okoomty: www.mygov.in/covid-19 1. world meter el akthr estekhlaas, t7'adeeth el bayanaat saree3 bas ab6a' men bno news, laken el wa7'a el sahela el estekhlaas bet5aleeh raqam wa7ed -  
  E: ١. وورلد ميتر الأكثر استخداماً، تحديث البيانات سريع بس أبطأ من بي إن أو نيوز، لكن الواجهة السهلة الاستخدام بتخليه رقم واحد -
- `29010:29`  
  F: 3nd el-bay3 mn Amazon.com, haytetsana3 el-montag dah 3nd el-talab est5daman wasay2 DVD-R el-2a2el lel-tasjeel. hayttabe2 seyasat el-2erja3 el-2asasy mn Amazon.com.  
  E: عند البيع من أمازون.كوم، سيتم تصنيع هذا المنتج عند الطلب باستخدام وسائط دي في دي-آر القابلة للتسجيل. سيتم تطبيق سياسة الإرجاع القياسية من أمازون.كوم.

## letter repeated 3+ (elongation)

- `2082:a16`  
  F: Microbiome el-ama2 el-beshy beyekhed ehtemam kteer el-yomyn dol ma3 bedaya rabt el-3olama lel-nezam el-baky el-moky el-kbeeer lel-ama2 bel-se7a w el-marad.  
  E: ميكروبيوم الأمعاء البشري بياخد اهتمام كتير اليومين دول مع بداية ربط العلماء للنظام البيئي الميكروبي الضخم للأمعاء بالصحة والمرض.
- `2533:8`  
  F: - Eh ally mmmkn at3lmh mn aswa2 el amthal? - De mmmkn tkoun ashl tary2a t3lm beha b m7'6wd 2syr.  
  E: - إيه اللي ممكن أتعلمه من أسوأ الأمثلة؟ - دي يمكن أسهل طريقة تتعلم بيها بمجهود قليل.
- `2648:25`  
  F: - ttwfr el25tsabat el2bl elwlada lln2s elbalgat elly tm ta2ked 7mlhom lll6ofrat. yerga eltwasol m3 elmostashar elwrathy fe elma5tar lmnaga8at el25tsabat elmnaseba abl jma3 3yana ma 2bl elwlada.  
  E: - تتوفر الاختبارات السابقة للولادة للإناث البالغات اللاتي تم تأكيد حملهن للطفرات. يرجى التواصل مع المستشار الوراثي في المختبر لمناقشة الاختبارات المناسبة قبل جمع عينة ما قبل الولادة.
- `2766:3`  
  F: - El ta3reef hya 2ewsat (w sa3at bttsma m7adddat); w b3d kda, hya dayman mertbta bel 2asma2.  
  E: - ال التعريف هي صفات (و ساعات بتتسمى محددات)؛ و بالتالي، هي دايماً مرتبطة بالاسماء.
- `2985:a0`  
  F: ta3reef: ta2a qly; kamen, 7ala soghayara mn el ma3aden lyha ed taweeela, 3adaan btekon lyha reglayn  
  E: (عرض تطابق دقيق) مقلاة تعريف: طاسة قلي؛ كمان، حلة صغيرة من المعدن ليها يد طويلة، عادةً بيكون ليها رجلين
- `3159:7`  
  F: - Waw, 7aga 7elwa enhom byhtamo bel mawady3 de w bytna2sho feha. Ana dayman ba2ol en el as7'7a de btsebb masha'kel keteeer w bet2'3'er 3al 2amn el balad.  
  E: - واو، حاجة حلوة إنهم بيهتموا بالمواضيع دي وبيتناقشوا فيها. أنا دايماً بقول إن الأسلحة دي بتسبب مشاكل كتير وبتأثر على أمن البلاد.
- `3750:12`  
  F: - hhh, 7elwa di, 3andko estad fe elbet?  
  E: - ههههه، حلوة دي، عندكوا استاد في البيت؟
- `4023:10`  
  F: el-tahzeer beta3o beyshaddd 3la el-ta3leeqat elly 2alelha el-sana elly fatet en 7atta protocol Kyoto besbos el-e7tesab el-7arary, welly ketir bey3tebroh 2asy gedan, mesh haykoon kafe letegneb karesa manakheya.  
  E: التحذير بتاعه بيشدد على التعليقات اللي قالها السنة اللي فاتت إن حتى بروتوكول كيوتو بخصوص الاحتباس الحراري، واللي كتير بيعتبروه قاسي جداً، مش هيكون كافي لتجنب كارثة مناخية.

## very short line (<=2 words)

- `266:10`  
  F: bram'6et el'3'6ab  
  E: برمجة الألعاب
- `333:6`  
  F: el-byanat)  
  E: البيانات)
- `923:4`  
  F: Rytam October  
  E: ريتم أكتوبر
- `1020:1`  
  F: Byanat elwathika  
  E: بيانات
- `1199:7`  
  F: t7ya masr!  
  E: تحيا مصر!
- `1264:2`  
  F: Magamla NASA  
  E: مجاملة ناسا
- `1303:a0`  
  F: el-goro7 el-geldeya  
  E: الجروح الجلدية
- `1742:8`  
  F: Ash3et el-shams  
  E: أشعة الشمس

## code / formula-like symbols

- `528:25`  
  F: altwl walwzn: a=0.00955 (0.00522 - 0.01748), b=3.20 (3.04 - 3.36), balsm altwl alkly, bna2 3la tqdyrat lhnw3 wal3a2lt (t7t) alfr3yh (almsdr 93245  
  E: الطول والوزن: أ=٠.٠٠٩٥٥ (٠.٠٠٥٢٢ - ٠.٠١٧٤٨)، ب=٣.٢٠ (٣.٠٤ - ٣.٣٦)، بالسم الطول الكلي، بناءً على تقديرات لهذا النوع والعائلة (تحت) الفرعية (المصدر ٩٣٢٤٥
- `580:7`  
  F: (mawdoo3 el-mosh3'ala: Lua=Mahaly)  
  E: (موضوع المساعدة: لوا=محلي)
- `663:12`  
  F: fa el 3akasy beta3 el 0 howa el 0. w dah ma3naah en -0 == 0.  
  E: فالعكسي بتاع الـ ٠ هو الـ ٠. وده معناه إن -٠ == ٠.
- `2055:a0`  
  F: El asmak zat el z3aneef el sha3'ya > Asmak el renga > 3ayela el bathylagidae  
  E: الأسماك ذات الزعانف الشعاعية > أسماك الرنجة > عائلة الباثيلاجيداي
- `4491:a7`  
  F: - elkalamat elra2seyya > jwaneb el-mora7a fe etefaqeyet eltrips  
  E: - الكلمات الرئيسية > جوانب المرونة في اتفاقية التريبس
- `6857:44`  
  F: sahlan gedan ennak t3raf en elshreet 3omro ma hyrw7 2ab3d mn nehayat elshreet (mmethal b '>') wdah by5ally 2alat Turing m7dodah el5atyah.  
  E: سهل جداً إنك تعرف إن الشريط عمره ما هيروح أبعد من نهاية الشريط (مُمثّل بـ '>') وده بيخلى آلة تيورنج محدودة الخطية.
- `7466:32`  
  F: <- rago3 ela: kol el a5bar  
  E: <- رجوع إلى: كل الأخبار
- `7635:19`  
  F: > > wmhds rad l7ad dl2ty,  
  E: > > ومحدش رد لحد دلوقتي،

## very long line (>1000 chars)


## laughter (haha/hhhh)

- `1281:8`  
  F: sa7by: hahaha, ma3aky 7a2 ya soma, bas elmeza de momken tefidak law 3ayza te3refy men metawajed men so7abak 3ashan teklemy.  
  E: صاحبي: ههههه، معاكي حق يا سومة، بس الميزة دي ممكن تفيدك لو عايزة تعرفي مين متواجد من أصحابك عشان تكلميه.
- `3137:6`  
  F: - hahaha, ma3lesh ya om mohamed, rabena yehdeeh. bas 3ala fekra, el7araka baraka, lazzem nshage3hom w net7arak 3ashan nshof nata2ej.  
  E: - هههههه، معلش يا أم محمد، ربنا يهديه. بس على فكرة، الحركة بركة، لازم نشجعهم ونتحرك عشان نشوف نتيجة.
- `3750:12`  
  F: - hhh, 7elwa di, 3andko estad fe elbet?  
  E: - ههههه، حلوة دي، عندكوا استاد في البيت؟
- `7657:10`  
  F: - Hhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhh, mashy ya setty, yalla bena.  
  E: - ههههههههههههههههههههه، ماشي يا ستي، يلا بينا.
- `11808:a21`  
  F: Salma: Hhhh, en sha2 Allah, Rabena y7afez Masr w ahlaha.  
  E: سلمى: هههههه، إن شاء الله، ربنا يحفظ مصر وأهلها.
- `14909:20`  
  F: - Haha, en sha2 Allah hayb2o kwayesheen. Elmohim nestamte3 bel7afla.  
  E: - ههههه، إن شاء الله هيبقوا كويسين. المهم نستمتع بالحفلة.
- `17332:14`  
  F: - hahaha, rabena ysehll, el matshat de feha 7azaz, w rabena yktb elly feh el 5eer.  
  E: - ههههه، ربنا يسهل، الماتشات دي فيها حظوظ، وربنا يكتب اللي فيه الخير.
- `21522:5`  
  F: - law el ketla de 3al el gald, shaklha eh? hal hi zy el th2'lol wla feha 2or7?  
  E: - لو الكتلة دي على الجلد، شكلها إيه؟ هل هي زي الثؤلول ولا فيها قرح؟

## mostly numbers

- `2033:6`  
  F: 16 may 2012  
  E: ١٦ مايو ٢٠١٢
- `4857:1`  
  F: 1 yoolyeh 2004  
  E: ١ يوليه ٢٠٠٤
- `5924:43`  
  F: -mazmoor 136: 1  
  E: -مزمور ١٣٦: ١
- `6478:11`  
  F: 19 ywnyow 2006  
  E: ١٩ يونيو ٢٠٠٦
- `8838:1`  
  F: 24 April 2013  
  E: ٢٤ أبريل ٢٠١٣
- `10640:1`  
  F: 10 mayoo 2007  
  E: ١٠ مايو ٢٠٠٧
- `13314:2`  
  F: 3 November 2008, 2:13 pm  
  E: ٣ نوفمبر ٢٠٠٨، ٢:١٣ مساءً
- `17316:1`  
  F: 29 'Oktobar 1999 - 9 'Yanaay 2000  
  E: ٢٩ أكتوبر ١٩٩٩ - ٩ يناير ٢٠٠٠
