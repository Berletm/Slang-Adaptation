# Примеры перевода

Полные переводы английских фрагментов базовой HY-MT1.5-1.8B и модели с LoRA после первой эпохи дообучения. Тексты и ответы перенесены из сохранённых результатов без сокращений и исправлений.

Обе модели используют beam search с четырьмя лучами. Параметры архива: FP16, seed 42, max_new_tokens=2048, repetition_penalty=1.05.

## Star Wars

### Оригинал

> Anakin Skywalker: I saw your ship! What are you doing out here?  
> Padmé: I was so worried about you! Obi-Wan... told me terrible things.  
> Anakin Skywalker: What things?  
> Padmé: He said... you've turned to the Dark Side, that you... killed younglings!  
> Anakin Skywalker: Obi-Wan is trying to turn you against me.  
> Padmé: He cares about us.  
> Anakin Skywalker: Us?  
> Padmé: He knows. He wants to help you. Anakin, all I want is your love.  
> Anakin Skywalker: Love won't save you, Padmé. Only my new powers can do that.  
> Padmé: At what cost? You're a good person. Don't do this!  
> Anakin Skywalker: I won't lose you the way I lost my mother. I am becoming more powerful than any Jedi has ever dreamed of, and I'm doing it for you... to protect you.  
> Padmé: Come away with me. Help me raise our child. Leave everything else behind while we still can!  
> Anakin Skywalker: Don't you see? We don't have to run away anymore. I have brought peace to the Republic. I am more powerful than the Chancellor; I... I can overthrow him. And together, you and I can rule the galaxy... make things the way we want them to be!  
> Padmé: I don't believe what I'm hearing! Obi-Wan was right... you've changed!  
> Anakin Skywalker: \[growing angry\] I don't want to hear anymore about Obi-Wan. The Jedi turned against me. Don't you turn against me!  
> Padmé: \[crying\] I don't know you anymore! Anakin... you're breaking my heart! You're going down a path I can't follow!  
> Anakin Skywalker: Because of Obi-Wan?  
> Padmé: Because of what you've done... what you plan to do! Stop! Stop now... come back! I love you!  
> Anakin Skywalker: \[looks past Padmé to see Obi-Wan standing in the ship\] Liar!  
> Padmé: \[turns to see Obi-Wan, gasps\] No!  
> Anakin Skywalker: \[to Padmé\] You're with him! You've brought him here to kill me!  
> \[begins choking Padmé with the Force\]  
> Obi-Wan Kenobi: Let her go, Anakin!  
> Padmé: \[choking\] Anakin...  
> Obi-Wan Kenobi: Let... her... go!

### Beam search (4 луча)

<table width="100%">
<thead><tr><th width="50%">HY-MT</th><th width="50%">HY-MT с LoRA</th></tr></thead>
<tbody>
<tr>
<td width="50%" valign="top">
Анакин Скайвокер: Я видел твой корабль! Что ты здесь делаешь?<br>
Падме: Я так боялась за тебя! Оби-Ван… рассказал мне ужасные вещи.<br>
Анакин Скайвокер: Какие вещи?<br>
Падме: Он сказал… что ты перешел на ту сторону Тьмы, что ты убил маленьких детей!<br>
Анакин Скайвокер: Оби-Ван пытается заставить тебя противостоять мне.<br>
Падме: Он заботится о нас.<br>
Анакин Скайвокер: О нас?<br>
Падме: Он знает это. Он хочет помочь тебе. Анакин, все, чего я хочу – это твоего любви.<br>
Анакин Скайвокер: Любовь не сможет спасти тебя, Падме. Только мои новые силы могут это сделать.<br>
Падме: За какую цену? Ты хороший человек. Не делай этого!<br>
Анакин Скайвокер: Я не хочу потерять тебя так же, как потерял свою мать. Я становлюсь сильнее, чем когда-либо мечтал Джедай. И я делаю это ради тебя… чтобы защитить тебя.<br>
Падме: Пойдем со мной. Помоги мне воспитать нашего ребенка. Оставь все остальное позади, пока еще можем!<br>
Анакин Скайвокер: Разве ты не понимаешь? Нам больше не нужно бежать. Я привел мир в Республику. Я сильнее, чем канцлер… Я могу свергнуть его. И вместе мы сможем править галактикой… сделать все так, как мы хотим!<br>
Падме: Я не могу верить тому, что слышу! Оби-Ван был прав… ты изменился!<br>
Анакин Скайвокер: [возмущенно] Я больше не хочу слышать о Оби-Ване. Джедаи перешли на мою сторону. Не становись против меня!<br>
Падме: [плачет] Я больше не узнаю тебя! Анакин… ты разрываешь мое сердце! Ты идешь по пути, который я не могу следовать!<br>
Анакин Скайвокер: Из-за Оби-Вана?<br>
Падме: Из-за того, что ты сделал… из-за того, что ты собираешься сделать! Прекрати! Возвращайся! Я люблю тебя!<br>
Анакин Скайвокер: [смотрит на Оби-Вана, который стоит рядом с кораблем] Лжец!<br>
Падме: [оборачивается, чтобы увидеть Оби-Вана] Нет!<br>
Анакин Скайвокер: [к Падме] Ты с ним! Ты привела его сюда, чтобы убить меня!<br>
[начинает душить Падме с помощью Силы]<br>
Оби-Ван Кеноби: Отпусти ее, Анакин!<br>
Падме: [душится] Анакин…<br>
Оби-Ван Кеноби: Отпусти ее…
</td>
<td width="50%" valign="top">
Анакин Скайвокер: Я видел твой корабль! Что ты здесь делаешь?<br>
Падме: Я так боялась за тебя! Оби-Ван... рассказал мне ужасные вещи.<br>
Анакин Скайвокер: Какие вещи?<br>
Падме: Он сказал... ты перешел на Тёмную сторону, что ты... убил малолетних!<br>
Анакин Скайвокер: Оби-Ван пытается заставить тебя противостоять мне.<br>
Падме: Он заботится о нас.<br>
Анакин Скайвокер: О нас?<br>
Падме: Он знает. Он хочет помочь тебе. Анакин, все, что я хочу - это твоя любовь.<br>
Анакин Скайвокер: Любовь не спасёт тебя, Падме. Только мои новые силы могут это сделать.<br>
Падме: За что? Ты хороший человек. Не делай этого!<br>
Анакин Скайвокер: Я не потеряю тебя так, как потерял мать. Я становлюсь сильнее, чем мечтал когда-либо любой Джедай, и я делаю это ради тебя... чтобы защитить тебя.<br>
Падме: Возьми меня с собой. Помоги воспитать нашего ребёнка. Оставь всё остальное, пока ещё можешь!<br>
Анакин Скайвокер: Ты не видишь? Нам больше не нужно бежать. Я принёс мир в Республику. Я сильнее канцлера, я... я могу свергнуть его. И вместе мы сможем править галактикой... сделать всё так, как мы хотим!<br>
Падме: Я не верю тому, что слышу! Оби-Ван был прав... ты изменился!<br>
Анакин Скайвокер: [возмущаясь] Я больше не хочу слышать о Оби-Ване. Джедаи перешли на мою сторону. Не становись против меня!<br>
Падме: [плачет] Я больше не знаю тебя! Анакин... ты разбиваешь моё сердце! Ты идешь по пути, который я не могу пройти!<br>
Анакин Скайвокер: Из-за Оби-Вана?<br>
Падме: Из-за того, что ты сделал... из-за того, что ты собираешься сделать! Прекрати! Прекрати сейчас... вернись! Я люблю тебя!<br>
Анакин Скайвокер: [смотрит мимо Падме, чтобы увидеть стоящего в корабле Оби-Вана] Лжец!<br>
Падме: [оборачивается, чтобы увидеть Оби-Вана, ахает] Нет!<br>
Анакин Скайвокер: [к Падме] Ты с ним! Ты привёл его сюда, чтобы убить меня!<br>
[начинает душить Падме Силой]<br>
Оби-Ван Кеноби: Отпусти её, Анакин!<br>
Падме: [душится] Анакин...<br>
Оби-Ван Кеноби: Отпусти... её... отпусти!
</td>
</tr>
</tbody>
</table>

## Stronger

### Оригинал

> \- What is this?  
> \- Open it.  
> \- What is it?  
> \- Open it.  
> \- Why?  
> \- Open the letter.   
> \- "Someone small and wonderful is about to happen to you." "Someone small and..." Is this a fuckin' joke?  
> \- No, it's not a joke.  
> \- Why would I joke about this?  
> \- Is this like a...  
> \- Yeah.  
> \- Like what... (STAMMERS) I can't do this.   
> \- Someone else you don't show up for.  
> \- Erin, you... You...   
> \- Jeff, I gave up my family for you. And my job. I'm not giving this up, too. This is bigger than you.  
> \- I thought you were careful.  
> \- Careful?  
> \- I can't do this.(STAMMERS) I can't do it. I can't raise a kid. I can't look after him. I can't... I can't look… (ERIN SIGHS) What am I supposed to do? I'm supposed to chase after him? Like, I'm supposed to chase after him? How am I gonna take care of him? I'm gonna... I'm gonna mess him up.   
> \- Yes, you are gonna mess him up. But not because you don't have legs. Because you're a fucking kid still. You let your mom push you around like a baby in a stroller.   
> \- Oh, fuck you, Erin. You do! Fuck you, Erin!   
> \- You just have to show up for once.  
> \- Show up?  
> \- Yes.  
> \- Show up?  
> \- Yes!  
> I fucking showed up for you! I showed up! I was standing there for you!  
> \- Oh, fuckin' what...   
> \- And look what it got me!   
> \- So this is my fault, then?   
> \- I showed up for you!   
> \- All of this is my fault, right?   
> \- I showed up for you!   
> \- It doesn't scare me! Just show up, that's it!   
> \- I can't! I can't! I can't! I can't do it! Why do you even want me? Why? I'm such a fuckup! Can't do it. I'm not... I can't do it. I can't.

### Beam search (4 луча)

<table width="100%">
<thead><tr><th width="50%">HY-MT</th><th width="50%">HY-MT с LoRA</th></tr></thead>
<tbody>
<tr>
<td width="50%" valign="top">
Что это такое?  <br>
Откройте его.  <br>
Что это вообще такое?  <br>
Откройте его.  <br>
Зачем?  <br>
Откройте это письмо.  <br>
“К вам скоро придет кто-то маленький и замечательный.” Это же просто шутка, да?  <br>
Нет, это не шутка.  <br>
Зачем я должен шутить по этому поводу?  <br>
Это что, какое-то…  <br>
Да.  <br>
Какое именно… (Сглатывает слюну) Я не могу этого сделать.  <br>
Кто-то другой не сможет прийти к вам.  <br>
Эрин, ты… ты…  <br>
Джефф, я отказалась от своей семьи ради тебя. И от работы тоже. Я не собираюсь отказываться от этого. Это важнее, чем ты можешь представить.  <br>
Я думала, что ты будешь осторожен.  <br>
Осторожен?  <br>
Я не могу этого сделать. (Сглатывает слюну) Я не могу воспитывать ребенка. Я не могу заботиться о нем. Я не могу… я не могу… (Эрин вздыхает) Что мне делать? Мне нужно бежать за ним? Как я буду заботиться о нем? Я все испорчу.  <br>
Да, ты все испорчишь. Но не потому, что у тебя нет ног. Потому что ты все еще ребенок. Ты позволяешь своей маме держать тебя в руках, как маленького ребенка.  <br>
О, черт возьми, Эрин. Ты делаешь это! Черт возьми, Эрин!  <br>
Тебе просто нужно прийти к нему хотя бы раз.  <br>
Прийти?  <br>
Да.  <br>
Прийти?  <br>
Да!  <br>
Я действительно пришла к тебе! Я стояла там ради тебя!  <br>
О, черт возьми…  <br>
И смотри, что из этого вышло!  <br>
Значит, это моя вина, да?  <br>
Я пришла к тебе!  <br>
Все это моя вина, не так ли?  <br>
Я пришла к тебе!  <br>
Меня это не пугает! Просто приди к нему!  <br>
Я не могу! Я не могу! Я не могу этого сделать! Зачем ты вообще хочешь меня? Почему? Я такой никчемный человек! Я не могу этого сделать. Я не могу…
</td>
<td width="50%" valign="top">
&#45; Что это?<br>
&#45; Открой.<br>
&#45; Что это?<br>
&#45; Открой.<br>
&#45; Почему?<br>
&#45; Открой письмо.<br>
&#45; "К тебе скоро придёт кто-то маленький и прекрасный". "К тебе кто-то маленький и..." Это ебучая шутка?<br>
&#45; Нет, это не шутка.<br>
&#45; Зачем мне шутить на эту тему?<br>
&#45; Это что-то вроде...<br>
&#45; Да.<br>
&#45; Вроде чего... (СТАММЕРЫ) Я не могу.<br>
&#45; Кто-то другой, к которому ты не приходишь.<br>
&#45; Эрин, ты... Ты...<br>
&#45; Джефф, я отдала свою семью за тебя. И свою работу. Я не отдам и эту. Это больше, чем ты.<br>
&#45; Я думал, ты осторожна.<br>
&#45; Осторожна?<br>
&#45; Я не могу. (СТАММЕРЫ) Я не могу. Я не могу воспитывать ребенка. Я не могу за ним присматривать. Я не могу... Я не могу смотреть... (ЭРИН СОКАЕТ) Что я должна делать? Я должна за ним гнаться? Как, я должна за ним гнаться? Как я буду за ним присматривать? Я буду... Я буду его портить.<br>
&#45; Да, ты будешь его портить. Но не потому, что у тебя нет ног. Потому что ты ещё ебучий ребёнок. Ты позволяешь своей маме тебя толкать как младенца в коляске.<br>
&#45; Ох, ебать тебя, Эрин. Ты делаешь! Ебать тебя, Эрин!<br>
&#45; Тебе просто нужно прийти хоть раз.<br>
&#45; Прийти?<br>
&#45; Да.<br>
&#45; Прийти?<br>
&#45; Да!<br>
Я пришёл за тебя! Я пришёл! Я стоял там за тебя!<br>
&#45; Ох, ебать тебя...<br>
&#45; И смотри, что мне это дало!<br>
&#45; Так это моя вина, значит?<br>
&#45; Я пришёл за тебя!<br>
&#45; Всё это моя вина, да?<br>
&#45; Я пришёл за тебя!<br>
&#45; Меня это не пугает! Просто приходи, вот и всё!<br>
&#45; Я не могу! Я не могу! Я не могу! Я не могу! Зачем ты вообще хочешь меня? Зачем? Я такая ебаная! Не могу. Я не... Я не могу. Я не могу.
</td>
</tr>
</tbody>
</table>

## The Sopranos

### Оригинал

>
> – I thought we were steppin' out. I got two broads in the car. You said Adriana went to stay at her mother's. No wonder. This place looks like a fucking sty'. What's wrong with you? Talk to me. This ain't like you, kid. I ran into Billy Cracchiolo.   
> – The meter maid? What about him?  
> – Told me the regular cops in Nutley are lookin' for a guy. Blew off a kid's toe for no good reason in Russos bakery. Drove a Lexus.   
> – Does Tony know about this?  
> – What's going on, Chrissy?   
> – Been workin' my ass off on this movie script. You know how many pages i got? Nineteen.   
> – That a lot or a little?   
> – Books say movie’s supposed to be about 120 pages. Got this fuckin’ computer. I thought it would do a lot of it.   
> – You ain’t bein’ frank about the business, kid?   
> – I would never do that. It’s only "suggested by".   
> – That writer, with the bullfights, blew his own fuckin’ head off.   
> – I bought a script-writtin’ program and everything.   
> – My advice. Put that thing down a while. We go get our joints copped and tomorrow the words will come blowin’ out your ass.   
> – You ever feel like nothin’ good was ever gonna happen to you?  
> – Yeah. And nothin’ did. So what? I’m alive. I’m surviving.  
> – That’s it. I don’t wanna just survive. Says in these movie-writing books that every character has an arc. You understand? Like everybody starts out somewheres, and then they do somethin’ or somethin’ gets done to them, it changes their life. That’s called their arc. Where’s my arc? Take Richard Kimble, all right? No, that’s no good. His arc is run, run, jump off a damn run. Uhhh. Keanu Reeves, devil’s advocate. You see that?   
> – Al.   
> – Right. Keanu is a lawyer. Gets all turned on by money, power and the devil. Then his wife says to him, “you’re not the man i married.” Leaves him. You see the arc? He starts down here. He ends up here. Where’s my arc, Paulie?   
> – Kid, Richard Kimble, the devil’s whatever, those are all make-believe. Hey, I got no arc either. I was born, grew up, spent a few years in the army, a few more in the can and here i am. A half-wise guy. So what?   
> – I got no identity. I mean even Brendan Filone’s got an identity. He’s dead. I killed that fuckin’ Emil Kolar and nothin’. I don’t even move up a notch. All i got is nightmares. That polish, czech, slavic, whatever the he is, is hautin’ me in my dreams every night.   
>

### Beam search (4 луча)

<table width="100%">
<thead><tr><th width="50%">HY-MT</th><th width="50%">HY-MT с LoRA</th></tr></thead>
<tbody>
<tr>
<td width="50%" valign="top">
Я думал, что мы уже выбрались из этой ситуации. У меня в машине две девушки. Ты сказал, что Адриана осталась у своей матери. Неудивительно. Это место похоже на настоящий стильный дом. Что с тобой происходит? Поговори со мной. Это не похоже на тебя, парень. Я встретил Билли Крачоло.  <br>
– Метрист? Что с ним?  <br>
– Он сказал мне, что полиция Натли ищет какого-то парня. Он отрубил ногу мальчику без всякой причины в пекарне Руссо. У него была машина марки Lexus.  <br>
– Знает ли об этом Тони?  <br>
– Что происходит, Крисси?  <br>
– Я усердно работаю над сценарием этого фильма. Знаешь, сколько страниц у меня уже есть? Девятнадцать.  <br>
– Много или мало?  <br>
– В книгах написано, что сценарий должен иметь около 120 страниц. У меня есть компьютер. Я думал, что он поможет мне с написанием сценария.  <br>
– Ты не говоришь правду о своих делах, парень.  <br>
– Я никогда не буду так делать. Это всего лишь предположения.  <br>
– Этот писатель, который писал сценарии… он сам убил себя.  <br>
– Я купил программу для написания сценариев.  <br>
– Мой совет: отложи это на потом. Давайте возьмем наркотики, а завтра слова из сценария будут напоминать кошмары.  <br>
– Чувствуешь, что ничего хорошего с тобой не будет?  <br>
– Да. И ничего не происходит. Ну и что? Я живой. Я выживаю.  <br>
– Это все. Я не хочу просто выживать. В книгах о написании сценариев говорится, что у каждого персонажа есть свой путь развития. Понимаешь? Каждый человек начинает свой путь где-то, а потом что-то происходит с ним, и это меняет его жизнь. Это называется его путем развития. Где мой путь развития, Полли?  <br>
– Парень, Ричард Кимбл, дьявол… это все выдумки. У меня тоже нет никакого пути развития. Я родился, вырос, несколько лет служил в армии, потом попал в тюрьму. У меня нет никакой идентичности. Даже Брендан Филоне имеет свою идентичность. Он мертв. Я убил этого ублюдка Эмила Колара, и ничего больше. У меня только кошмары. Этот полироль, чешский, славянский… что бы он ни был, он мучает меня каждую ночь.
</td>
<td width="50%" valign="top">
&#45; Я думал, что мы выезжаем. У меня в машине две шишки. Ты сказал, что Адриана поехала к своей маме. Неудивительно. Это место выглядит как хуйня. Что с тобой? Поговори со мной. Это не похоже на тебя, малыш. Я столкнулся с Билли Краччоло.<br>
&#45; С уборщиком? А что с ним?<br>
&#45; Сказал мне, что обычные полицейские в Натли ищут мужчину. Разбил ногу ребенку без всякой причины в пекарне Руссо. Возил Лексус.<br>
&#45; Тони знает об этом?<br>
&#45; Что происходит, Крисси?<br>
&#45; Я усердно работал над этим сценарием фильма. Знаешь, сколько у меня получилось страниц? Девятнадцать.<br>
&#45; Много или мало?<br>
&#45; Книги говорят, что фильм должен быть около 120 страниц. У меня есть этот хуйня компьютер. Я думал, что он сделает многое.<br>
&#45; Ты не честен насчет бизнеса, малыш?<br>
&#45; Я никогда бы так не сделал. Это только "предложено".<br>
&#45; Этот писатель, с боксами, взорвал себе хуйню.<br>
&#45; Я купил программу для написания сценария и все такое.<br>
&#45; Мой совет. Отложи это на время. Мы поедем и завтра слова будут вылетать из тебя.<br>
&#45; Ты когда-нибудь чувствовал, что с тобой ничего хорошего не случится?<br>
&#45; Да. И ничего не случилось. Так что? Я живой. Я выживаю.<br>
&#45; Вот именно. Я не хочу просто выживать. В этих книгах про написание фильмов говорится, что каждый персонаж имеет свою арку. Ты понимаешь? Как все начинают где-то, потом они что-то делают или с ними что-то происходит, это меняет их жизнь. Это называется их аркой. Где моя арка? Возьми Ричарда Кимбла, ладно? Нет, это не то. Его арка - беги, беги, прыгни с этой хуйни. Уху. Кеану Ривз, адвокат дьявола. Ты видишь?<br>
&#45; Ал.<br>
&#45; Да. Кеану - адвокат. Все возбуждается из-за денег, власти и дьявола. Потом его жена говорит ему: "ты не тот мужчина, за которого я вышла замуж". Оставляет его. Ты видишь арку? Он начинается здесь. Он заканчивается здесь. Где моя арка, Полли?<br>
&#45; Малыш, Ричард Кимбл, дьявол всё что угодно, это всё выдумка. Эй, у меня тоже нет арки. Я родился, вырос, проработал несколько лет в армии, еще несколько лет в тюрьме и вот я. Наполовину умный парень. Так что?<br>
&#45; У меня нет идентичности. Я имею в виду, даже у Брендана Филона есть идентичность. Он мертв. Я убил этого хуя Эмиля Колара и ничего. Я даже не поднимаюсь на одну ступеньку. У меня есть только кошмары. Этот польский, чешский, славянский, кто бы он ни был, каждую ночь душит меня в моих кошмарах.<br>

</td>
</tr>
</tbody>
</table>

## Теорема Гаусса — Остроградского

### Оригинал

>
> The Gauss-Ostrogradsky theorem (or Divergence Theorem) states that the outward flux of a vector field through a closed surface equals   
> the volume integral of the divergence of that field over the region enclosed.   
> It links surface integrals to volume integrals, serving as a fundamental tool in physics for fluid dynamics and electromagnetism.  
>

### Beam search (4 луча)

<table width="100%">
<thead><tr><th width="50%">HY-MT</th><th width="50%">HY-MT с LoRA</th></tr></thead>
<tbody>
<tr>
<td width="50%" valign="top">
Теорема Гаусса–Остроградского (или теорема диффузии) гласит, что внешний поток векторного поля через замкнутую поверхность равен объемном интегралу диффузии этого поля в области, ограниченной этой поверхностью. Эта теорема связывает поверхностные интегралы с объемными интегралами. Она является важным инструментом в физике, используемым для расчетов в области гидродинамики и электромагнетизма.
</td>
<td width="50%" valign="top">
Теорема Гаусса-Остроградского (или Теорема дифференцирования) утверждает, что внешний поток векторного поля через замкнутую поверхность равен объёмному интегралу дифференцирования этого поля на область, охватываемую им. Она связывает поверхностные интегралы с объёмными, являясь фундаментальным инструментом в физике для динамики жидкости и электромагнетизма.<br>

</td>
</tr>
</tbody>
</table>
