# Story continuations

English passages below are unedited greedy continuations. Chinese passages are translations. Each section identifies the training run, checkpoint, device and generation limit. Expand a prompt to read the outputs, including repetitions and unfinished passages.

Run the same prompt with the matching checkpoint or released reference using [generate_story.py](../generate_story.py).

## Story-packed training · key and flashlight

Dynamic checkpoint at step 135,500. CPU FP32, greedy decoding, up to 512 new tokens.

<details>

<summary>1. Jack gave the key to his sister Rose before he went to play. Later,…</summary>

**Prompt**

> Jack gave the key to his sister Rose before he went to play. Later, Dad wanted to open the shed. He asked Jack for the key. Jack pointed to

> 杰克出去玩之前，把钥匙交给了妹妹罗丝。后来爸爸想打开棚屋，就问杰克要钥匙。杰克指向……

**Dynamic channel mixer** · 131 text tokens · EOS

> the big wooden door. Dad said, "Let's open it!"
> Jack and Dad opened the door. Inside, there was a big surprise. It was a big, shiny box. Dad said, "This is for you!" Jack was so excited. He hugged the box and said, "Thank you, Dad!"
> Jack and Dad opened the box. Inside, there was a big, new toy. Jack was so happy. He said, "Thank you, Dad!" Dad said, "You're welcome, Jack!"
> Jack and Dad played with the toy all day. Jack was so happy. He was so thankful for the surprise.

**中文译文**

> 那扇大木门。爸爸说：“我们把它打开吧！”
>
> 杰克和爸爸打开了门。里面有个大惊喜：一个又大又闪亮的盒子。爸爸说：“这是给你的！”杰克兴奋极了。他抱住盒子说：“谢谢你，爸爸！”
>
> 杰克和爸爸打开盒子。里面有个崭新的大玩具。杰克高兴极了。他说：“谢谢你，爸爸！”爸爸说：“不客气，杰克！”
>
> 杰克和爸爸玩了一整天的玩具。杰克很开心。他非常感激这份惊喜。

**Official TinyStories-28M** · 95 text tokens · EOS

> the shed and said, "I found it!"
>
> Dad opened the shed and inside was a big box. He said, "This is a special box. It's full of toys!"
>
> Jack was so excited. He opened the box and found lots of fun things. He said, "I'm so happy I found this key!"
>
> Dad smiled and said, "I'm glad you found it. Now you can play with all the toys!"

**中文译文**

> 棚屋，说：“我找到它了！”
>
> 爸爸打开了棚屋，里面有一个大盒子。他说：“这是个特别的盒子。里面装满了玩具！”
>
> 杰克兴奋极了。他打开盒子，发现里面有好多好玩的东西。他说：“我真高兴自己找到了这把钥匙！”
>
> 爸爸微笑着说：“我很高兴你找到了它。现在你可以玩这些玩具了！”

</details>

<details>

<summary>2. The lights went out while Anna was looking for her teddy bear. She c…</summary>

**Prompt**

> The lights went out while Anna was looking for her teddy bear. She could not see under the bed. Dad handed her a flashlight. Anna

> 安娜正在找她的泰迪熊，灯突然灭了。她看不清床底下。爸爸递给她一支手电筒。安娜……

**Dynamic channel mixer** · 286 text tokens · EOS

> was so excited. She put it on and turned it on. She looked around and saw a big, yellow teddy bear. She hugged it tight.
> Anna was so happy. She hugged the bear tight. She felt so loved. She wanted to keep the bear forever.
> But then, Anna's mom came out. She was very angry. She said, "Anna, you must not take things without asking. You must be punished." Anna was scared. She did not want to make her mom angry. She said, "Sorry, mom."
> Anna's mom said, "It's okay, Anna. I know you were just curious. But you have to be careful. You can't take things without asking. That's not nice."
> Anna nodded. She said, "Okay, mom. I will be careful. I will not take things without asking. I will not take things without asking. I will be good."
> Anna's mom smiled. She said, "Good girl. Now, let's go and play with your teddy bear. But remember, you have to be good."
> Anna agreed. She said, "Okay, mom. I will be good. I will be good."
> Anna and her mom went to play with her teddy bear. They had fun. Anna was happy. She learned a lesson. She learned to be good. She learned to be good.

**中文译文**

> 兴奋极了。她把它戴上，又打开了它。她环顾四周，看见一只黄色的大泰迪熊。她紧紧抱住了它。
>
> 安娜很开心。她紧紧抱着熊，觉得自己被爱包围着。她想永远留着这只熊。
>
> 可是这时，安娜的妈妈出来了。她很生气，说：“安娜，你不能不问一声就拿东西。你得受罚。”安娜害怕了。她不想惹妈妈生气。她说：“对不起，妈妈。”
>
> 妈妈说：“没事，安娜。我知道你只是好奇。但你得小心。你不能不问一声就拿东西。这样不好。”
>
> 安娜点点头，说：“好的，妈妈。我会小心。我不会不问一声就拿东西。我不会不问一声就拿东西。我会乖的。”
>
> 妈妈笑了，说：“好孩子。现在我们去玩你的泰迪熊吧。不过记住，你要乖。”
>
> 安娜答应了。她说：“好的，妈妈。我会乖的。我会乖的。”
>
> 安娜和妈妈去玩她的泰迪熊。她们玩得很开心。安娜很高兴。她得到了一个教训。她学会了做个乖孩子。她学会了做个乖孩子。

**Official TinyStories-28M** · 134 text tokens · EOS

> turned it on and shone it around the room. She saw her teddy bear on the floor. She was happy. She hugged her teddy bear and said, "I found you, teddy. You are safe."
>
> Dad smiled and said, "You are very smart, Anna. You found your teddy bear. You are a good helper. Now, let's go to the kitchen and have some cookies. How does that sound?"
>
> Anna nodded and said, "That sounds good, Dad. I love cookies. And I love you."
>
> Dad said, "I love you too, Anna. You are my sweet girl."

**中文译文**

> 打开手电筒，向房间四周照了照。她看见自己的泰迪熊在地板上。她很高兴。她抱住泰迪熊说：“找到你了，小熊。你安全了。”
>
> 爸爸微笑着说：“安娜，你真聪明。你找到了你的泰迪熊。你真是个好帮手。现在我们去厨房吃点饼干吧。你觉得怎么样？”
>
> 安娜点点头说：“听起来不错，爸爸。我喜欢饼干。我也爱你。”
>
> 爸爸说：“我也爱你，安娜。你是我的乖女儿。”

</details>

## Story-packed training · three further prompts

Dynamic checkpoint at step 132,750. CPU FP32, greedy decoding, up to 512 new tokens.

<details>

<summary>1. Molly set two cups on the table, one for herself and one for Dad. Th…</summary>

**Prompt**

> Molly set two cups on the table, one for herself and one for Dad. Then Grandma came in and asked for a cup of tea too. Molly looked at the table and said,

> 莫莉在桌上摆了两个杯子，一个给自己，一个给爸爸。这时奶奶走进来，说她也想喝杯茶。莫莉看着桌子说：

**Dynamic channel mixer** · 145 text tokens · EOS

> "Yes, I can have a cup of tea."
> Grandma smiled and said, "That's a great idea. I'm sure you can do it."
> Molly was so excited. She grabbed a cup and started to pour the tea into the cup. She poured it into the cup and then she poured it into the cup.
> Grandma said, "That's a great job, Molly. You did a great job."
> Molly smiled and said, "I'm glad I could do it."
> Grandma smiled and said, "I'm so proud of you, Molly. You are a great helper."
> Molly beamed with pride and said, "I'm a great helper!"

**中文译文**

> “好呀，我可以喝杯茶。”
>
> 奶奶微笑着说：“这是个好主意。我相信你能做到。”
>
> 莫莉兴奋极了。她拿起一个杯子，开始往杯子里倒茶。她把茶倒进杯子里，然后又把茶倒进杯子里。
>
> 奶奶说：“做得真棒，莫莉。你做得真棒。”
>
> 莫莉笑着说：“我很高兴我做到了。”
>
> 奶奶微笑着说：“莫莉，我真为你骄傲。你真是个好帮手。”
>
> 莫莉骄傲得笑开了花，说：“我是个好帮手！”

**Official TinyStories-28M** · 145 text tokens · EOS

> "No, this is my tea."
>
> Grandma was not happy. She said, "Molly, you must be polite. You can have a cup of tea, but you must be polite."
>
> Molly thought for a moment and then said, "I'm sorry, Grandma. I will be polite."
>
> Grandma smiled and said, "That's very good, Molly. Now, let's have some tea together."
>
> So Molly and Grandma had a nice cup of tea together. Molly was very polite and said, "Thank you, Grandma."
>
> Grandma smiled and said, "You're welcome, Molly. I'm glad you're being polite."

**中文译文**

> “不行，这是我的茶。”
>
> 奶奶不高兴了。她说：“莫莉，你得有礼貌。你可以喝杯茶，但你得有礼貌。”
>
> 莫莉想了一会儿，然后说：“对不起，奶奶。我会有礼貌的。”
>
> 奶奶微笑着说：“这就对了，莫莉。现在我们一起喝点茶吧。”
>
> 于是莫莉和奶奶一起愉快地喝了茶。莫莉很有礼貌地说：“谢谢你，奶奶。”
>
> 奶奶微笑着说：“不客气，莫莉。看到你这么有礼貌，我很高兴。”

</details>

<details>

<summary>2. Finn's paper boat was stuck under a little bridge. He could see it,…</summary>

**Prompt**

> Finn's paper boat was stuck under a little bridge. He could see it, but his arm was too short to reach it. A long stick lay on the bank. Finn picked up the stick and

> 芬恩的纸船卡在一座小桥下面。他能看到纸船，可胳膊太短，够不着。岸边有一根长棍。芬恩捡起棍子，

**Dynamic channel mixer** · 116 text tokens · EOS

> tried to pull it. He was so excited!
> He pulled and pulled, but the stick was too short. He tried again and again, but it was no use. He was getting frustrated.
> Then, Finn's mom came in the room. She saw the stick and said, "It's okay, Finn. You can try again. Just try and pull the stick."
> Finn was so happy. He pulled and pulled, and finally the stick was free. He was so proud of himself. He had pulled the stick and he had made a great success.

**中文译文**

> 试着拉了拉它。他兴奋极了！
>
> 他拉呀拉，可棍子太短了。他试了一次又一次，还是没用。他开始有些沮丧。
>
> 这时，芬恩的妈妈走进了房间。她看到棍子，说：“没事的，芬恩。你可以再试一次。试着拉一拉棍子就好。”
>
> 芬恩高兴极了。他拉呀拉，最后棍子终于挣脱出来了。他为自己感到骄傲。他拉动了棍子，取得了很大的成功。

**Official TinyStories-28M** · 93 text tokens · EOS

> used it to get the paper boat out. He was very happy and proud of himself.
>
> He ran back to his mom and showed her his paper boat. His mom smiled and said, "Wow, Finn, you are very clever. You made a beautiful paper boat. I am very proud of you." Finn felt very happy and hugged his mom. He said, "Thank you, mom. I love you. And I love my paper boat."

**中文译文**

> 用它把纸船弄了出来。他非常高兴，也为自己感到骄傲。
>
> 他跑回妈妈身边，把纸船拿给她看。妈妈微笑着说：“哇，芬恩，你真聪明。你做了一只漂亮的纸船。我真为你骄傲。”芬恩很开心，抱住了妈妈。他说：“谢谢你，妈妈。我爱你。我也爱我的纸船。”

</details>

<details>

<summary>3. Before bed, Zoe asked Grandpa to wake her if it snowed. Early the ne…</summary>

**Prompt**

> Before bed, Zoe asked Grandpa to wake her if it snowed. Early the next morning he tapped on her door. Zoe jumped out of bed, pulled back the curtain, and

> 睡觉前，佐伊请爷爷在下雪时叫醒她。第二天一大早，爷爷轻轻敲了敲她的门。佐伊跳下床，拉开窗帘，然后……

**Dynamic channel mixer** · 85 text tokens · EOS

> ran to the window. She saw the snowflakes falling from the sky. She smiled and said, "Thank you, Grandpa!"
> Grandpa smiled back and said, "You're welcome, Zoe. You're a very brave girl." He gave her a hug and a kiss, and then went back to bed. Zoe felt very happy and warm. She had a good day. She had a good day.

**中文译文**

> 跑到窗边。她看见雪花从天上飘落。她笑着说：“谢谢你，爷爷！”
>
> 爷爷也对她笑了笑，说：“不客气，佐伊。你是个非常勇敢的女孩。”他抱了抱她，亲了她一下，然后回去睡觉了。佐伊觉得很开心，也很温暖。她度过了美好的一天。她度过了美好的一天。

**Official TinyStories-28M** · 109 text tokens · EOS

> ran outside. She saw the snowflakes falling from the sky and it was so beautiful.
>
> Zoe was so excited that she started to jump and twirl around in the snow. She laughed and laughed as the snow tickled her. She made snow angels and threw snowballs at her Grandpa.
>
> After a while, Zoe got tired and went back inside. She was so happy that she had such a fun day playing in the snow. She thanked Grandpa for waking her up and gave him a big hug.

**中文译文**

> 跑到了外面。她看见雪花从天上飘落，真是太美了。
>
> 佐伊兴奋得在雪地里又蹦又转圈。雪花挠得她痒痒的，她笑个不停。她躺在雪地里划出雪天使的形状，还朝爷爷扔雪球。
>
> 过了一会儿，佐伊累了，便回到屋里。这一天在雪地里玩得这么开心，她高兴极了。她谢谢爷爷叫醒她，并给了爷爷一个大大的拥抱。

</details>

## Story-packed training · seven prompts at 512 tokens

Dynamic checkpoint at step 130,500. CPU FP32, greedy decoding, up to 512 new tokens.

<details>

<summary>1. Lily put her red ball in a box and went outside. While she was away,…</summary>

**Prompt**

> Lily put her red ball in a box and went outside. While she was away, Tom took the ball out of the box and put it under the bed. When Lily came back, she opened the box and

> 莉莉把红球放进盒子里，出门了。趁她不在，汤姆把球拿出来，放到床底下。莉莉回来后，打开盒子，然后……

**Dynamic channel mixer** · 331 text tokens · EOS

> saw that it was full of toys. She was so happy and started to play with them.
> But then, Tom saw something that made her very angry. He said, "Lily, you can't play with my toys. They are mine and you have to give them back." Lily felt sad and angry. She said, "No, I want to play with my ball. You can't have it." Tom said, "Fine, I don't want to play with your ball. I'm going to play with something else."
> Lily went inside and found a book. She opened it and saw many pictures of animals. She liked the pictures and the words. She said, "This is a book. I can read it and learn new things." Tom said, "No, this is my book. I don't want to read it." Lily said, "No, this is my book. I want to read it and learn more things." Tom said, "No, this is my book. You can't read it. You have to share." Lily said, "No, I don't. I want to read it and learn more things." Tom said, "Fine, I'll share. But you have to do what I say." He took the book and ran away.
> Lily was very upset. She cried and cried. She wanted to read the book and learn more things. She wanted to be friends with Tom. She wanted to play with him and share the book. But Tom was gone. He had taken the book and ran away. He did not come back. He was very bad.

**中文译文**

> 看见里面装满了玩具。她高兴极了，开始玩了起来。
>
> 但这时，汤姆看到了一件让她非常生气的事。他说：“莉莉，你不能玩我的玩具。它们是我的，你得还给我。”莉莉既伤心又生气。她说：“不，我想玩我的球。不给你。”汤姆说：“好吧，我不想玩你的球了。我要去玩别的。”
>
> 莉莉进屋找到一本书。她打开书，看到了很多动物的图片。她喜欢那些图画和文字。她说：“这是一本书。我可以读它，学到新东西。”汤姆说：“不，这是我的书。我不想读它。”莉莉说：“不，这是我的书。我想读它，学到更多东西。”汤姆说：“不，这是我的书。你不能读。你得分享。”莉莉说：“不，我才不用。我想读它，学到更多东西。”汤姆说：“好，我跟你分享。但你得听我的。”他拿起书跑了。
>
> 莉莉非常难过。她哭个不停。她想读那本书，学到更多东西。她想和汤姆做朋友，想和他一起玩，一起看那本书。可汤姆已经走了。他拿着书跑掉了，再也没回来。他真坏。

</details>

<details>

<summary>2. Ben and his dad were walking home when it started to rain. Ben had a…</summary>

**Prompt**

> Ben and his dad were walking home when it started to rain. Ben had an umbrella in his bag. He

> 本和爸爸在回家的路上遇到了雨。本的包里有一把伞。他……

**Dynamic channel mixer** · 136 text tokens · EOS

> was so excited to go outside and play in the rain.
> His dad said, "Let's go to the park and have some fun!"
> Ben was so happy. He ran to the park and started to play in the rain. He was so happy and laughed as he ran around.
> But then, he heard a loud noise. It was a big, scary noise. Ben was scared and started to cry.
> His dad said, "It's okay Ben. We'll be okay. Let's go home and get you dry."
> So they went home and Ben was dry and warm. He was so happy to be home and he was no longer scared.

**中文译文**

> 一想到可以出去在雨里玩就兴奋极了。
>
> 爸爸说：“咱们去公园玩吧！”
>
> 本高兴极了。他跑到公园，在雨里玩起来。他特别开心，跑来跑去，一边跑一边笑。
>
> 可是，他突然听到了一声巨响。那声音又响又吓人。本害怕得哭了起来。
>
> 爸爸说：“没事的，本。我们会没事的。咱们回家把你弄干吧。”
>
> 于是他们回了家，本身上干了，也暖和了。他很高兴能回家，再也不害怕了。

</details>

<details>

<summary>3. Mia put an ice cube in a bowl. She left the bowl in the warm sun. An…</summary>

**Prompt**

> Mia put an ice cube in a bowl. She left the bowl in the warm sun. An hour later, she came back and saw that

> 米娅把一块冰放进碗里，把碗放在暖暖的阳光下。一个小时后，她回来一看，发现……

**Dynamic channel mixer** · 222 text tokens · EOS

> the cube was gone. She looked around, but she couldn't find it.
> Mia was very sad. She wanted to play with the cube, but it was gone. She looked everywhere, but it was nowhere to be found.
> Mia was very upset. She wanted to play with the cube, but it was gone. She started to cry.
> Then, Mia's mom came to help. She said, "Don't worry, Mia. We'll find it together." Mia was so happy. She hugged her mom and said, "Thank you, Mommy!"
> Mia and her mom went on a long journey to find the cube. They looked everywhere, but it was nowhere to be found. Mia was very sad. She missed the cube so much.
> But then, Mia's mom had an idea. She said, "Let's go to the park and see if we can find the cube." Mia was so happy. She ran to the park and found the cube. She was so excited! She hugged her mom and said, "Thank you, Mommy!"

**中文译文**

> 冰块不见了。她四处张望，却找不到它。
>
> 米娅很难过。她想玩那块冰，可它不见了。她到处找，哪里也找不到。
>
> 米娅非常沮丧。她想玩那块冰，可它不见了。她哭了起来。
>
> 这时妈妈过来帮忙。她说：“别担心，米娅。我们一起把它找回来。”米娅高兴极了。她抱住妈妈说：“谢谢你，妈妈！”
>
> 米娅和妈妈踏上了寻找冰块的漫长旅途。她们到处找，却哪里也找不到。米娅很难过。她非常想念那块冰。
>
> 可就在这时，妈妈有了一个主意。她说：“咱们去公园，看能不能在那里找到冰块。”米娅高兴极了。她跑到公园，找到了冰块。她兴奋极了！她抱住妈妈说：“谢谢你，妈妈！”

</details>

<details>

<summary>4. Ella rang the little bell at the shop door. Nobody came. Then she sa…</summary>

**Prompt**

> Ella rang the little bell at the shop door. Nobody came. Then she saw a note on the counter. It said,

> 艾拉摇响了商店门口的小铃铛。没人来。然后她看到柜台上有张便条，上面写着……

**Dynamic channel mixer** · 109 text tokens · EOS

> "I'm here!" Ella was so excited. She wanted to ring the bell.
> Ella went to the bell and rang it. Everyone in the shop heard her ring. Everyone was so happy. Ella was so proud of herself.
> The bell made a loud noise. Ella was so happy. She had rang the bell all by herself. Everyone clapped and cheered.
> The bell made a loud sound. Ella was so proud of herself. She had rang the bell all by herself. Everyone was so happy.

**中文译文**

> “我在这儿！”艾拉兴奋极了。她想摇铃。
>
> 艾拉走到铃铛前，摇了摇它。店里所有人都听到了铃声。大家都很开心。艾拉为自己感到骄傲。
>
> 铃铛发出一声巨响。艾拉很高兴。她全靠自己摇响了铃铛。大家都鼓掌欢呼。
>
> 铃铛发出响亮的声音。艾拉为自己感到骄傲。她全靠自己摇响了铃铛。大家都很开心。

</details>

<details>

<summary>5. Sam had three apples in his basket. He gave one to his sister and on…</summary>

**Prompt**

> Sam had three apples in his basket. He gave one to his sister and one to his dad. When Sam looked in the basket again,

> 萨姆的篮子里有三个苹果。他给了姐姐一个，给了爸爸一个。当萨姆再次看向篮子时，……

**Dynamic channel mixer** · 110 text tokens · EOS

> he saw that the apples were all gone. He was very sad.
> Sam's dad saw how sad he was and decided to help him. He took the apples and put them in a special place. He said, "These apples will be here soon."
> Sam was so happy. He hugged his dad and said, "Thank you for helping me."
> Sam's dad smiled and said, "You're welcome. I'm glad you like them."
> Sam and his dad went home and Sam ate his apples. He was very happy.

**中文译文**

> 他发现苹果全没了。他很难过。
>
> 爸爸见他这么难过，决定帮帮他。他拿起那些苹果，把它们放在一个特别的地方。他说：“这些苹果很快就会在这里了。”
>
> 萨姆高兴极了。他抱住爸爸说：“谢谢你帮我。”
>
> 爸爸微笑着说：“不客气。我很高兴你喜欢它们。”
>
> 萨姆和爸爸回家了，萨姆吃了他的苹果。他很高兴。

</details>

<details>

<summary>6. A little mouse found a purple mitten in the snow. It was much too bi…</summary>

**Prompt**

> A little mouse found a purple mitten in the snow. It was much too big for her paw, but it was just the right size for

> 一只小老鼠在雪地里找到一只紫色连指手套。戴在她的爪子上实在太大了，但大小刚好适合……

**Dynamic channel mixer** · 145 text tokens · EOS

> her. She put it on her foot and it fit perfectly. She was so happy and excited to show her friends.
> She ran to her friends and showed them the purple mitten. They all laughed and cheered as she twirled around. She was so proud of her new mitten.
> The little mouse was so happy that she wanted to show everyone her new purple mitten. She ran to her friends and showed them the mitten. They all laughed and cheered as she twirled around.
> The little mouse was so proud of her new purple mitten. She was so happy that she had found it. She put it on and twirled around with her friends, showing off her new purple mitten.

**中文译文**

> 她。她把它套在脚上，正合适。她高兴极了，迫不及待地想给朋友们看。
>
> 她跑去找朋友，给他们看那只紫色的手套。她转起圈来，大家都笑着欢呼。她为自己的新手套感到骄傲。
>
> 小老鼠非常高兴，想让所有人都看看她的新紫手套。她跑去找朋友，给他们看手套。她转起圈来，大家都笑着欢呼。
>
> 小老鼠为她的新紫手套感到骄傲。她很高兴自己找到了它。她戴上它，和朋友们一起转圈，炫耀她的新紫手套。

</details>

<details>

<summary>7. Nora and Max were making a birthday card for their grandma. They had…</summary>

**Prompt**

> Nora and Max were making a birthday card for their grandma. They had no crayons, but Max had an idea.

> 诺拉和马克斯正在给奶奶做生日贺卡。他们没有蜡笔，不过马克斯有了一个主意。

**Dynamic channel mixer** · 512 text tokens · length limit

> He wanted to make a big cake for his grandma's birthday.
> "Let's make a cake!" Max said.
> "No, let's make a big cake!" Nemo said.
> "No, let's make a big cake!" Max said.
> They argued and argued. They did not listen to each other. They did not share.
> Then, Max had an idea. He wanted to make a big cake for his grandma's birthday. He thought it would be fun. He took a big piece of cake and put it on top of the cake. He tried to cut it with a knife.
> But the cake was too big. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. It did not fit. But fit. It did not fit. It fit. It did not fit. It fit. It was fit. It

**中文译文**

> 他想给奶奶做一个大大的生日蛋糕。
>
> “咱们做个蛋糕吧！”马克斯说。
>
> “不，咱们做个大蛋糕！”尼莫说。
>
> “不，咱们做个大蛋糕！”马克斯说。
>
> 他们争来争去。谁也不听谁的。他们也不肯分享。
>
> 这时，马克斯又有了一个主意。他想给奶奶做一个大大的生日蛋糕。他觉得这会很好玩。他拿了一大块蛋糕，放在蛋糕上面。他试着用刀切它。
>
> 可是蛋糕太大了。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。放不下。但合适。放不下。它合适。放不下。它合适。它是合适的。它……

</details>

## Story-packed training · end of epoch two

Dynamic checkpoint at step 71,926. CPU FP32, greedy decoding, up to 256 new tokens.

<details>

<summary>1. Lily put her red ball in a box and went outside. While she was away,…</summary>

**Prompt**

> Lily put her red ball in a box and went outside. While she was away, Tom took the ball out of the box and put it under the bed. When Lily came back, she opened the box and

**Dynamic channel mixer** · 148 text tokens · EOS

> saw a big, shiny ball. She was very happy and ran to it.
> "Wow, Tom, this is a nice ball!" she said.
> Tom smiled and said, "Yes, it is. Do you want to play with me?"
> Lily nodded and said, "Yes, I want to play with you. But I need to go back to the box and get the ball."
> Tom said, "OK, let's go back to the box and get the ball. Then we can play with it together."
> They ran to the box and started to play. They threw the ball and caught it. They had fun and laughed. They did not care if they were in trouble. They were happy.

**Official TinyStories-28M** · 58 text tokens · EOS

> saw her red ball. She was so happy!
>
> Lily said, "Thank you, Tom!" Tom said, "You're welcome, Lily!" They played with the red ball together and had lots of fun. From that day on, Lily and Tom became best friends.

</details>

<details>

<summary>2. Ben and his dad were walking home when it started to rain. Ben had a…</summary>

**Prompt**

> Ben and his dad were walking home when it started to rain. Ben had an umbrella in his bag. He

**Dynamic channel mixer** · 256 text tokens · length limit

> was so excited to go out and play.
> "Let's go home, Ben," said his dad.
> "OK," said Ben.
> They walked and walked until they reached a big house. Ben was so happy. He ran to the door and opened it. Inside, he saw a big room with a lot of toys. He wanted to play with them all.
> "Ben, come in," said his dad. "We can play with the toys. We can make a castle, a car, or a doll. We can make a castle, a boat, or a boat. We can make a castle, a boat, or a boat. We can make a castle, a boat, or a boat. We can make a boat, a boat, or a boat, or anything we want."
> Ben nodded. He liked to play with his dad. He liked to make things. He liked to make things.
> But then, he saw a big box in the corner. It was full of toys. He had an idea. He took the box and ran to the box. He opened it and took out a doll. He put the doll on the floor. He made a boat, boat, boat, boat and boat. He made a

**Official TinyStories-28M** · 133 text tokens · EOS

> was so excited to go outside and play in the rain.
>
> When they got home, Ben's dad said, "Let's go to the park and play in the rain!" Ben was so happy. He put on his raincoat and ran outside.
>
> Ben and his dad played in the rain for a long time. They jumped in puddles and splashed each other. Ben was having so much fun.
>
> When it was time to go home, Ben's dad said, "Let's go home now, Ben. We can play in the rain again tomorrow!" Ben smiled and said, "Yes, let's go home!"

</details>

<details>

<summary>3. Mia put an ice cube in a bowl. She left the bowl in the warm sun. An…</summary>

**Prompt**

> Mia put an ice cube in a bowl. She left the bowl in the warm sun. An hour later, she came back and saw that

**Dynamic channel mixer** · 222 text tokens · EOS

> the bowl was empty. She was sad.
> Mia's mom saw her sad face. She hugged her and said, "Don't worry, Mia. We can make a new bowl of ice cream. It will be yummy and sweet."
> Mia smiled and said, "Thank you, mom. You are the best."
> Mia's mom said, "You're welcome, Mia. I love you."
> Mia's mom said, "I love you too, Mia. You are a good sister."
> Mia said, "I love you too, mom."
> Mia's mom said, "I love you too, Mia. You are a good sister."
> Mia said, "I love you too, mom."
> Mia's mom said, "I love you too, Mia. You are a good sister."
> Mia said, "I love you too, mom."
> Mia's mom said, "I love you too, Mia. You are a good sister."
> Mia said, "I love you too, mom."

**Official TinyStories-28M** · 111 text tokens · EOS

> the bowl was empty.
>
> Mia was sad. She had forgotten to put the bowl back in the freezer. She looked around and saw a big, white freezer. She opened it and saw that it was full of ice cream.
>
> Mia smiled. She knew that she had to put the bowl back in the freezer. She put the bowl back in the cold freezer and closed the door.
>
> Mia was happy. She had remembered to put the bowl back in the cold freezer. Now she could enjoy the ice cream.

</details>

<details>

<summary>4. Ella rang the little bell at the shop door. Nobody came. Then she sa…</summary>

**Prompt**

> Ella rang the little bell at the shop door. Nobody came. Then she saw a note on the counter. It said,

**Dynamic channel mixer** · 164 text tokens · EOS

> "Please, can I have a little bit of a little bit of a little girl?"
> Ella was very excited. She ran to the shop and asked the shopkeeper, "Can I have a little bit of a little girl?"
> The shopkeeper smiled and said, "Of course you can, but you must be very careful. That way you can get a little bit of a little girl."
> Ella thanked the shopkeeper and went back to the shop. She was so happy to get a little girl. She was so excited to get her little girl.
> When she arrived, the shopkeeper gave her a little bit of a little girl. Ella was so happy and she thanked the shopkeeper. She ran home with her little girl and she was so happy to have a little girl.

**Official TinyStories-28M** · 89 text tokens · EOS

> "You can have the bell if you can answer a question."
>
> Ella was very excited. She thought and thought, but she couldn't think of an answer. Then she remembered the bell in her pocket. She took it out and rang it.
>
> The bell made a loud ringing sound. Ella was so happy. She had found the answer to her question. She thanked the bell and ran home with her bell.

</details>

<details>

<summary>5. Sam had three apples in his basket. He gave one to his sister and on…</summary>

**Prompt**

> Sam had three apples in his basket. He gave one to his sister and one to his dad. When Sam looked in the basket again,

**Dynamic channel mixer** · 170 text tokens · EOS

> he saw a big, red apple. He was so excited and he wanted to take it.
> Sam's dad said, "No, Sam. That apple is too big for you. You can't take it."
> But Sam was very stubborn and he kept asking. Finally, his dad said, "No, Sam. That apple is too big for you. You can have it if you want."
> Sam was very sad and he started to cry. He wanted the apple so badly. He asked his dad, "Please, can I have it?"
> His dad said, "No, Sam. You can't have it. It is too big for you. You can't take it."
> Sam was very sad and he started to cry. He was so stubborn and he never got the apple. He never got the apple.

**Official TinyStories-28M** · 76 text tokens · EOS

> he saw that the apples were all gone. He was sad.
>
> Sam's dad said, "Don't worry, Sam. We can go to the store and buy more apples." Sam smiled and said, "Yay!"
>
> So, Sam and his dad went to the store and bought more apples. Sam was so happy. He was no longer sad.

</details>

<details>

<summary>6. A little mouse found a purple mitten in the snow. It was much too bi…</summary>

**Prompt**

> A little mouse found a purple mitten in the snow. It was much too big for her paw, but it was just the right size for

**Dynamic channel mixer** · 175 text tokens · EOS

> her. She was so happy and she wanted to show it to her friends.
> She ran to the kitchen and asked her mom, "Mom, can I have a purple mitten?"
> Her mom smiled and said, "Yes, you can have a purple mitten, but you must be careful. It's very special."
> The little mouse was so excited and she ran to the living room to get her mitten. She put it on and it was so soft and warm. She was so happy and she couldn't wait to show it to her friends.
> The little mouse ran around the house, showing off her new purple mitten to all her friends. They all said it was so pretty and they wanted to try it on.
> The little mouse was so proud of her new mitten and she couldn't wait to show it to her friends.

**Official TinyStories-28M** · 78 text tokens · EOS

> her. She put it on and it fit perfectly.
>
> The mouse was so happy that she decided to take a nap. She curled up in the warm sun and fell asleep.
>
> When she woke up, the sun was setting. She looked around and saw that the sky was filled with purple clouds. She smiled and knew that she had found the perfect place to sleep.

</details>

<details>

<summary>7. Nora and Max were making a birthday card for their grandma. They had…</summary>

**Prompt**

> Nora and Max were making a birthday card for their grandma. They had no crayons, but Max had an idea.

**Dynamic channel mixer** · 256 text tokens · length limit

> He wanted to draw a picture of a big tree and a bird. He said, "I will draw a bird and a bird. Then we can make a bird and a bird."
> They took a paper and a crayon and drew a bird and a bird. They made a bird and a bird and a bird. They put them on the table and said, "Look, we made a bird and a bird. They are very pretty."
> They were very happy with their bird and their bird. They said, "We are the best bird ever. We love you, Grandma."
> But then, Max's mom came in. She saw the paper and the crayon and the bird and the bird. She said, "Oh no, what have you done? You are very naughty. You have to clean up this mess and say sorry."
> She took the paper and the crayon and the crayon and the paper and the crayon and the paper and the paper and the paper and the paper and the paper and the paper and the paper and the paper and the paper and the paper and the paper and the paper and the paper and the paper and the paper and the paper and the paper and the paper and the paper and

**Official TinyStories-28M** · 189 text tokens · EOS

> He said, "Let's make a card for grandma. She will love it."
>
> Nora agreed. She said, "Yes, let's do that. What do we need?"
>
> Max said, "We need crayons, scissors, glue, and stickers. And some glitter and stickers."
>
> Nora said, "That sounds fun. Let's do it."
>
> They worked together to make a card for grandma. They used the crayons, the glue, and the stickers. They made a beautiful card. They wrote, "Happy birthday, grandma. We love you." They put the card in an envelope and wrote grandma's address. They asked their mom to help them mail it.
>
> They waited for grandma to come. They hoped she would like their card. They hoped she would like their card. They hoped she would not be mad. They hoped she would be happy.

</details>

## Earlier flat-block training · four prompts at epoch two

Dynamic checkpoint at step 56,622. CPU FP32, greedy decoding, up to 256 new tokens.

<details>

<summary>1. Ella rang the little bell at the shop door. Nobody came. Then she sa…</summary>

**Prompt**

> Ella rang the little bell at the shop door. Nobody came. Then she saw a note on the counter. It said,

> 艾拉摇响了商店门口的小铃铛。没人来。接着她看见柜台上有张便条，上面写着：

**Dynamic channel mixer** · 256 text tokens · length limit

> "I'm sorry, I didn't know. I was just looking at the mail. I didn't know it was so far away."
> Ella was very sad. She wanted to know what was inside the mail. She asked her mom, "Mommy, what is the mail?"
> Her mom said, "It's a letter from the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mailman. He sent it to the mail

**中文译文**

> “对不起，我不知道。我只是在看邮件。我不知道它离得那么远。”
>
> 艾拉很伤心。她想知道邮件里有什么。她问妈妈：“妈妈，邮件是什么？”
>
> 妈妈说：“这是一封邮递员寄来的信。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮递员。他把信寄给了邮……

**Official TinyStories-28M** · 89 text tokens · EOS

> "You can have the bell if you can answer a question."
>
> Ella was very excited. She thought and thought, but she couldn't think of an answer. Then she remembered the bell in her pocket. She took it out and rang it.
>
> The bell made a loud ringing sound. Ella was so happy. She had found the answer to her question. She thanked the bell and ran home with her bell.

**中文译文**

> “如果你能回答一个问题，就可以拿走这个铃铛。”
>
> 艾拉非常兴奋。她想了又想，却想不出答案。然后她想起口袋里有个铃铛。她把它拿出来，摇了摇。
>
> 铃铛发出响亮的铃声。艾拉高兴极了。她找到了那个问题的答案。她向铃铛道了谢，带着铃铛跑回了家。

</details>

<details>

<summary>2. Sam had three apples in his basket. He gave one to his sister and on…</summary>

**Prompt**

> Sam had three apples in his basket. He gave one to his sister and one to his dad. When Sam looked in the basket again,

> 萨姆的篮子里有三个苹果。他给了姐姐一个，又给了爸爸一个。萨姆再次往篮子里一看，

**Dynamic channel mixer** · 120 text tokens · EOS

> he saw a big, red apple. He was so happy! He wanted to eat it all.
> Sam's dad saw the apple and said, "Sam, that apple is very expensive. You must be careful with it. You must not touch it." Sam nodded and said, "Okay, dad. I will be careful."
> Sam took the apple and went back to the basket. He was careful not to touch it. He put the apple in his basket and went home. Sam was happy to have his apple back. He learned that it is important to be careful with expensive things.

**中文译文**

> 他看见一个又大又红的苹果。他高兴极了！他想把它整个吃掉。
>
> 萨姆的爸爸看见那个苹果，说：“萨姆，那个苹果很贵。你一定要小心。你不能碰它。”萨姆点点头说：“好的，爸爸。我会小心的。”
>
> 萨姆拿起苹果，回到篮子旁。他小心翼翼地避免碰到它。他把苹果放进篮子里，回家了。能拿回自己的苹果，萨姆很高兴。他明白了，对待贵重的东西要小心。

**Official TinyStories-28M** · 76 text tokens · EOS

> he saw that the apples were all gone. He was sad.
>
> Sam's dad said, "Don't worry, Sam. We can go to the store and buy more apples." Sam smiled and said, "Yay!"
>
> So, Sam and his dad went to the store and bought more apples. Sam was so happy. He was no longer sad.

**中文译文**

> 他发现苹果全没了。他很伤心。
>
> 爸爸说：“别担心，萨姆。我们可以去商店再买些苹果。”萨姆笑着说：“好耶！”
>
> 于是萨姆和爸爸去了商店，买了更多苹果。萨姆非常高兴。他再也不难过了。

</details>

<details>

<summary>3. A little mouse found a purple mitten in the snow. It was much too bi…</summary>

**Prompt**

> A little mouse found a purple mitten in the snow. It was much too big for her paw, but it was just the right size for

> 一只小老鼠在雪地里发现了一只紫色的连指手套。套在她的爪子上实在太大了，但大小刚好可以给

**Dynamic channel mixer** · 66 text tokens · EOS

> her.
> The mouse was so happy to have found the mitten. She put it on her paw and it felt so nice. She was so happy to have found the mitten.
> The mouse and the mitten were best friends forever. They played together every day and had lots of fun. The end.

**中文译文**

> 她。
>
> 小老鼠很高兴自己找到了这只手套。她把它套在爪子上，感觉真舒服。她很高兴自己找到了这只手套。
>
> 小老鼠和手套成了永远的好朋友。她们每天一起玩，玩得很开心。故事结束了。

**Official TinyStories-28M** · 78 text tokens · EOS

> her. She put it on and it fit perfectly.
>
> The mouse was so happy that she decided to take a nap. She curled up in the warm sun and fell asleep.
>
> When she woke up, the sun was setting. She looked around and saw that the sky was filled with purple clouds. She smiled and knew that she had found the perfect place to sleep.

**中文译文**

> 她。她把它戴上，正合适。
>
> 小老鼠很高兴，决定打个盹。她蜷缩在暖暖的阳光下，睡着了。
>
> 她醒来时，太阳正落山。她环顾四周，看到天上布满了紫色的云。她微笑起来，知道自己找到了一个最适合睡觉的地方。

</details>

<details>

<summary>4. Nora and Max were making a birthday card for their grandma. They had…</summary>

**Prompt**

> Nora and Max were making a birthday card for their grandma. They had no crayons, but Max had an idea.

> 诺拉和马克斯正在给奶奶做生日贺卡。他们没有蜡笔，不过马克斯想到了一个主意。

**Dynamic channel mixer** · 256 text tokens · length limit

> He said, "Let's make a card for grandma. She will love it and we can give it to her. Then we can give it to her when she comes home."
> Lily and Max liked the idea. They said, "OK, let's do that. We can make a card for grandma. We can give her a hug and a kiss. Then we can give her a hug and a kiss. Then we can give her a kiss and a kiss. She will love us and she will love us."
> They took the card and the crayons and went to the kitchen. They found some paper, crayons, and stickers. They made a card for grandma. They gave it to her and said, "We are sorry for being naughty. We hope she will love you and we will love you. You are a good and sweet and you will love us."
> Grandma smiled and hugged them. She said, "Thank you, Lily and Max. You are very kind and generous. You are my good and you make me happy. I love you very much. You are my good and you make me happy. I love you very much."
> Lily and Max hugged grandma and kissed her. They said, "We love

**中文译文**

> 他说：“我们给奶奶做张卡片吧。她会喜欢的，我们可以把卡片送给她。然后等她回家，我们就可以把卡片送给她。”
>
> 莉莉和马克斯都喜欢这个主意。他们说：“好啊，就这么做。我们可以给奶奶做张卡片。我们可以抱抱她，亲亲她。然后我们可以抱抱她，亲亲她。然后我们可以亲她一下，再亲一下。她会爱我们，她会爱我们。”
>
> 他们拿着卡片和蜡笔去了厨房。他们找到了一些纸、蜡笔和贴纸。他们给奶奶做了一张卡片，送给她，说：“对不起，我们太淘气了。我们希望她会爱你，我们也会爱你。你是个好的、甜的，你会爱我们。”
>
> 奶奶笑着抱住他们，说：“谢谢你们，莉莉和马克斯。你们真善良，也很慷慨。你们是我的好，你们让我开心。我非常爱你们。你们是我的好，你们让我开心。我非常爱你们。”
>
> 莉莉和马克斯抱住奶奶，亲了亲她。他们说：“我们爱……

**Official TinyStories-28M** · 189 text tokens · EOS

> He said, "Let's make a card for grandma. She will love it."
>
> Nora agreed. She said, "Yes, let's do that. What do we need?"
>
> Max said, "We need crayons, scissors, glue, and stickers. And some glitter and stickers."
>
> Nora said, "That sounds fun. Let's do it."
>
> They worked together to make a card for grandma. They used the crayons, the glue, and the stickers. They made a beautiful card. They wrote, "Happy birthday, grandma. We love you." They put the card in an envelope and wrote grandma's address. They asked their mom to help them mail it.
>
> They waited for grandma to come. They hoped she would like their card. They hoped she would like their card. They hoped she would not be mad. They hoped she would be happy.

**中文译文**

> 他说：“我们给奶奶做张卡片吧。她会喜欢的。”
>
> 诺拉同意了。她说：“好啊，就这么做。我们需要什么？”
>
> 马克斯说：“我们需要蜡笔、剪刀、胶水和贴纸。还要一些闪粉和贴纸。”
>
> 诺拉说：“听起来很好玩。我们来做吧。”
>
> 他们一起给奶奶做卡片，用上了蜡笔、胶水和贴纸。他们做出了一张漂亮的贺卡，在上面写道：“生日快乐，奶奶。我们爱你。”他们把卡片装进信封，写上奶奶的地址，请妈妈帮忙寄出去。
>
> 他们等着奶奶来。他们希望她会喜欢这张卡片。他们希望她会喜欢这张卡片。他们希望她不会生气。他们希望她会开心。

</details>

## Earlier flat-block training · three prompts at epoch two

Dynamic checkpoint at step 56,622. CUDA FP32, greedy decoding, up to 256 new tokens.

<details>

<summary>1. Lily put her red ball in a box and went outside. While she was away,…</summary>

**Prompt**

> Lily put her red ball in a box and went outside. While she was away, Tom took the ball out of the box and put it under the bed. When Lily came back, she opened the box and

**Dynamic channel mixer** · 92 text tokens · EOS

> saw that the ball was gone. She was very sad and started to cry.
> Tom felt bad for Lily and wanted to help her. He said, "I'm sorry, Lily. I didn't mean to take your ball. I didn't mean to make you cry." Lily was still sad, but she forgave Tom. They played together and had fun. The moral of the story is that it's important to be kind and share with others.

**Official TinyStories-28M** · 58 text tokens · EOS

> saw her red ball. She was so happy!
>
> Lily said, "Thank you, Tom!" Tom said, "You're welcome, Lily!" They played with the red ball together and had lots of fun. From that day on, Lily and Tom became best friends.

</details>

<details>

<summary>2. Ben and his dad were walking home when it started to rain. Ben had a…</summary>

**Prompt**

> Ben and his dad were walking home when it started to rain. Ben had an umbrella in his bag. He

**Dynamic channel mixer** · 113 text tokens · EOS

> was so excited to go outside and play.
> When they got home, Ben ran inside and his dad said, "Ben, it's time to go inside now. It's getting cold outside."
> Ben was sad, but he knew his dad was right. He said, "Okay, dad. I'm coming back tomorrow."
> Ben's dad smiled and said, "That's right. You can come back tomorrow and play with your friends."
> Ben was so happy. He said, "Yes, dad. I'm ready to go home now."

**Official TinyStories-28M** · 133 text tokens · EOS

> was so excited to go outside and play in the rain.
>
> When they got home, Ben's dad said, "Let's go to the park and play in the rain!" Ben was so happy. He put on his raincoat and ran outside.
>
> Ben and his dad played in the rain for a long time. They jumped in puddles and splashed each other. Ben was having so much fun.
>
> When it was time to go home, Ben's dad said, "Let's go home now, Ben. We can play in the rain again tomorrow!" Ben smiled and said, "Yes, let's go home!"

</details>

<details>

<summary>3. Mia put an ice cube in a bowl. She left the bowl in the warm sun. An…</summary>

**Prompt**

> Mia put an ice cube in a bowl. She left the bowl in the warm sun. An hour later, she came back and saw that

**Dynamic channel mixer** · 117 text tokens · EOS

> the bowl was empty. She was very sad.
> Mia's mom saw her sad face and asked her what was wrong. Mia told her mom about the empty bowl. Her mom said, "Don't worry, Mia. We can find another bowl. Let's look together."
> Mia and her mom went outside and looked for a new bowl. They found one that was empty. Mia was happy again. She said, "Thank you, mom!" They went inside and found a new bowl. Mia and her mom played with the new bowl and had a fun day.

**Official TinyStories-28M** · 111 text tokens · EOS

> the bowl was empty.
>
> Mia was sad. She had forgotten to put the bowl back in the freezer. She looked around and saw a big, white freezer. She opened it and saw that it was full of ice cream.
>
> Mia smiled. She knew that she had to put the bowl back in the freezer. She put the bowl back in the cold freezer and closed the door.
>
> Mia was happy. She had remembered to put the bowl back in the cold freezer. Now she could enjoy the ice cream.

</details>
