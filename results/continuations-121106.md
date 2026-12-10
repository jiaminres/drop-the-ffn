## Ten validation story continuations · 十组验证集续写

Each opening comes from one of the 1,139 validation stories left after excluding exact training-set duplicates. Starting with the story IDs in ascending order, we shuffled them with Python’s `random.Random(42)` and took the first ten with at least four sentence endings and an opening two sentences long (18–72 tokens). The numbers below are one-based story IDs in the original validation file.

先将去重后的 1,139 篇验证故事按原编号排列，用随机种子 42 打乱，依次取出前 10 篇符合条件的故事。每篇至少有四处句末标点，前两句为 18–72 个 token。两个模型都只收到这两句开头，均在 CPU 上用 FP32 贪心解码，每次选概率最高的下一个 token。中文译文保留了英文里的重复、情节跳跃和未完句。

Both models used the same tokenizer and CPU FP32 greedy decoding, with a limit of 384 new tokens. Column Attention reached that limit on story #942. The other 19 continuations emitted the end-of-story token. [TinyStories validation data](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) · [Official two-layer checkpoint](https://huggingface.co/roneneldan/TinyStories-2Layers-33M/tree/f9cb5b1e9f9664843c179b9f7115d610c6df1be0)

<details open>
<summary>1. The queen · 女王 (#942)</summary>

**Shared opening · 共同输入**

> Once upon a time, in a far off land there lived a Queen. The Queen was a kind Queen who always looked out for the people of her kingdom.

*开头译文*

> 从前，在一个遥远的国度里，住着一位女王。这位女王十分善良，总是照顾着王国里的百姓。

**Column Attention · 第 121,106 步** (384-token limit reached · 达到长度上限，末句未完)

> One day, the Queen was walking through a forest when she heard a loud noise. She looked around and saw a dragon! The dragon was very big and had a big, scary face. The Queen was scared and started to run away.
> But then, the King came to the Queen's rescue. He was very brave and he shouted at the dragon. The dragon was scared and flew away. The King was very happy and he thanked the King for saving his kingdom.
> The King was very kind and he gave the King a big hug. The King was so happy that he had saved his kingdom. He was also very grateful to the King for being so brave.
> The King was very grateful to the King for saving his kingdom. He was so happy that he gave the King a special gift. The King was so grateful that he gave the King a big hug.
> The King was so happy that he had saved his kingdom. He was so grateful that he gave the King a big thank you. The King was so happy that he gave the King a big hug.
> The King was so grateful that he gave the King a big thank you. The King was so happy that he gave the King a big hug. The King was so grateful that he gave the King a big thank you.
> The King was so happy that he had saved his kingdom. He was so grateful that he gave the King a big hug. The King was so grateful that he gave the King a big hug too.
> The King was so grateful that he gave the King a big thank you. The King was so happy that he gave the King a big hug. The King was so grateful that he gave the King a big hug too.
> The King was so grateful that he gave the King a big thank you. The King was so happy that he gave the King a big hug. The King was so grateful that

*中文翻译*

> 一天，女王走在森林里，忽然听到一声巨响。她朝四周看了看，看到了一条龙！龙的个头很大，长着一张又大又吓人的脸。女王害怕了，拔腿就跑。
> 就在这时，国王赶来救女王。他非常勇敢，朝龙大喊。龙吓得飞走了。国王很高兴，他感谢国王救了他的王国。
> 国王十分和善，给了国王一个大大的拥抱。国王很高兴自己救了他的王国。他也非常感谢国王这么勇敢。
> 国王非常感谢国王救了他的王国。他高兴极了，送给国王一件特别的礼物。国王感激极了，给了国王一个大大的拥抱。
> 国王很高兴自己救了他的王国。他感激极了，好好地向国王道了谢。国王高兴极了，给了国王一个大大的拥抱。
> 国王感激极了，好好地向国王道了谢。国王高兴极了，给了国王一个大大的拥抱。国王感激极了，好好地向国王道了谢。
> 国王很高兴自己救了他的王国。他感激极了，给了国王一个大大的拥抱。国王感激极了，也给了国王一个大大的拥抱。
> 国王感激极了，好好地向国王道了谢。国王高兴极了，给了国王一个大大的拥抱。国王感激极了，也给了国王一个大大的拥抱。
> 国王感激极了，好好地向国王道了谢。国王高兴极了，给了国王一个大大的拥抱。国王感激得

**Official · TinyStories-2Layers-33M**

> One day, the Queen was walking in the forest when she saw a little girl. The little girl was crying and the Queen asked her what was wrong.
>
> The little girl said, "I lost my toy and I can't find it anywhere."
>
> The Queen said, "Don't worry, I will help you find it. Let's look together."
>
> So the Queen and the little girl searched the forest for the toy. They looked under rocks, behind trees, and even in the river. Finally, they found the toy in a bush.
>
> The little girl was so happy and thanked the Queen. The Queen smiled and said, "You're welcome. I'm glad I could help."
>
> The little girl hugged the Queen and said, "You're my hero!"
>
> The Queen smiled and said, "I'm glad I could help."

*中文翻译*

> 一天，女王在森林里散步，看见一个小女孩。小女孩正在哭，女王问她怎么了。
>
> 小女孩说：“我的玩具丢了，我到处都找不到。”
>
> 女王说：“别担心，我会帮你找到它。我们一起找吧。”
>
> 于是，女王和小女孩在森林里找起了玩具。她们找了石头底下、树后面，甚至连河里都找了。最后，她们在一丛灌木里找到了玩具。
>
> 小女孩高兴极了，向女王道了谢。女王微笑着说：“不用谢。能帮上忙，我很高兴。”
>
> 小女孩抱住女王说：“你是我的英雄！”
>
> 女王微笑着说：“能帮上忙，我很高兴。”

</details>

<details>
<summary>2. Lily’s wardrobe · 莉莉的衣橱 (#264)</summary>

**Shared opening · 共同输入**

> Once upon a time, there was a little girl named Lily. She had a big wardrobe in her room where she kept all her clothes.

*开头译文*

> 从前，有个叫莉莉的小女孩。她的房间里有个大衣柜，所有衣服都放在里面。

**Column Attention · 第 121,106 步**

> One day, Lily's mom asked her to help clean her room. Lily was happy to help and started to pick up her toys.
> Suddenly, Lily's mom got a phone call and had to leave the room. Lily was sad because she didn't want her mom to leave. But then, she remembered that her mom was very generous and always gave her hugs and kisses. So, Lily decided to be a good girl and help her mom clean her room.
> After they finished, Lily's mom came back and saw how clean her room was. She was so proud of Lily for being such a good helper. Lily felt happy and proud too. From that day on, Lily knew that being kind and helpful was the best thing to do.

*中文翻译*

> 一天，莉莉的妈妈叫她帮忙收拾房间。莉莉很乐意帮忙，开始捡拾自己的玩具。
> 突然，妈妈接到一个电话，不得不离开房间。莉莉很难过，因为她不想让妈妈离开。可随后，她想起妈妈很大方，总会抱抱她、亲亲她。于是，莉莉决定做个乖孩子，帮妈妈收拾房间。
> 等她们收拾完，妈妈回来了，看到房间干干净净的。莉莉是个这么好的小帮手，妈妈为她感到骄傲。莉莉也很高兴，很自豪。从那天起，莉莉知道了，待人和善、乐于助人是最好的做法。

**Official · TinyStories-2Layers-33M**

> One day, Lily's mom asked her to clean her room. Lily didn't want to clean her room, so she said no.
>
> Her mom said, "Lily, you need to clean your room. It's important to keep your things organized."
>
> Lily didn't listen and went to play with her toys. Later that day, Lily's mom came to her room and said, "Lily, you need to clean your room. It's important to keep things organized."
>
> Lily realized her mistake and started to clean her room. She found some toys she forgot and put them in the wardrobe. Her mom was happy and said, "Good job, Lily! Now your room is clean and organized."
>
> From that day on, Lily always kept her room clean and organized. She learned that it's important to listen to her mom and keep things organized.

*中文翻译*

> 一天，妈妈让莉莉收拾房间。莉莉不想收拾，就说不。
>
> 妈妈说：“莉莉，你得收拾房间。把自己的东西放整齐很重要。”
>
> 莉莉没听，跑去玩玩具了。那天晚些时候，妈妈来到她的房间，说：“莉莉，你得收拾房间。把东西放整齐很重要。”
>
> 莉莉知道自己错了，开始收拾房间。她找到了一些被自己忘掉的玩具，把它们放进了衣柜。妈妈很高兴，说：“干得好，莉莉！现在你的房间又干净又整齐了。”
>
> 从那天起，莉莉总是把房间收拾得干干净净、整整齐齐。她明白了，听妈妈的话、把东西放整齐很重要。

</details>

<details>
<summary>3. James gets dressed · 詹姆斯穿衣服 (#469)</summary>

**Shared opening · 共同输入**

> James was a 3 year old who loved to dress up every day. One day, he decided to dress in a crazy way; he wore his favourite green t-shirt, purple trousers and bright yellow shoes.

*开头译文*

> 詹姆斯三岁了，每天都喜欢打扮自己。有一天，他决定把自己打扮得古里古怪的，穿上了最喜欢的绿色 T 恤、紫裤子和亮黄色的鞋。

**Column Attention · 第 121,106 步**

> When he was done, he looked in the mirror and said, "Wow, I look so silly!"
> Then he went outside to play. He saw his friends playing in the park and he wanted to join them. He ran over and said, "Hi, my name is James. Want to play?"
> The other kids said, "Sure, we'd love to play with you!"
> So they all played together, running around and laughing. James was so happy that he had dressed up in his crazy way. He was so proud of himself.

*中文翻译*

> 打扮好以后，他照了照镜子，说：“哇，我看上去真傻！”
> 然后他出去玩了。他看见朋友们在公园里玩，也想加入他们。他跑过去说：“嗨，我叫詹姆斯。想一起玩吗？”
> 其他孩子说：“当然，我们很想和你一起玩！”
> 于是大家一起玩了起来，四处跑着，开心地笑着。詹姆斯真高兴自己今天打扮得这么古里古怪。他为自己感到很骄傲。

**Official · TinyStories-2Layers-33M**

> He was so excited to show off his outfit to all his friends.
>
> He ran around the house, showing off his outfit to everyone. He was so proud of his outfit that he decided to dress up every day. He would dress up in his best clothes and show off his outfit to all his friends.
>
> One day, he decided to dress up as a superhero. He put on a cape and a mask, and he even wore a mask. He was so excited to show off his outfit to all his friends.
>
> He ran around the house, showing off his outfit to everyone. Everyone was amazed at how crazy he looked. He was so proud of himself and he was so happy that he decided to dress up every day.
>
> The end.

*中文翻译*

> 一想到要向所有朋友炫耀这身打扮，他就兴奋极了。
>
> 他在屋子里跑来跑去，向每个人炫耀这身打扮。他对自己的装扮十分得意，决定每天都打扮一番。他要穿上自己最好的衣服，向所有朋友炫耀这身打扮。
>
> 有一天，他决定打扮成超级英雄。他披上披风，戴上面具，他甚至还戴了面具。一想到要向所有朋友炫耀这身打扮，他就兴奋极了。
>
> 他在屋子里跑来跑去，向每个人炫耀这身打扮。他那古里古怪的样子让大家都很惊讶。他为自己感到非常骄傲，高兴得决定每天都打扮一番。
>
> 故事结束了。

</details>

<details>
<summary>4. Tim at play · 爱玩耍的蒂姆 (#23)</summary>

**Shared opening · 共同输入**

> Once upon a time, there was a lively little boy named Tim. He loved to play and run all day.

*开头译文*

> 从前，有个活泼的小男孩叫蒂姆。他喜欢整天玩耍、奔跑。

**Column Attention · 第 121,106 步**

> One day, Tim saw a big tree and wanted to climb it.
> As Tim climbed the tree, he saw a little bird. The bird was sad because it could not find food. Tim wanted to help the bird, so he said, "Don't worry, little bird. I will help you find food."
> Tim and the bird looked around the tree. They found some seeds and seeds. The bird was very happy and said, "Thank you, Tim!" Tim felt good that he could help the bird.
> From that day on, Tim and the bird were best friends. They played together every day. Tim learned that helping others can make them happy and that is a good thing to do.

*中文翻译*

> 一天，蒂姆看见一棵大树，想爬上去。
> 蒂姆爬树时看见了一只小鸟。小鸟很伤心，因为它找不到食物。蒂姆想帮帮小鸟，于是说：“别担心，小鸟。我来帮你找食物。”
> 蒂姆和小鸟在树的四周找了找。他们找到了一些种子，还有种子。小鸟很高兴，说：“谢谢你，蒂姆！”能帮到小鸟，蒂姆心里很开心。
> 从那天起，蒂姆和小鸟成了最好的朋友。他们每天都一起玩。蒂姆明白了，帮助别人能让别人开心，这是一件好事。

**Official · TinyStories-2Layers-33M**

> One day, Tim found a big box in his room. He was very excited and wanted to see what was inside.
>
> Tim opened the box and found a big, shiny ball. He was so happy and started to play with it. He threw the ball up in the air and caught it. He played with the ball all day long.
>
> But then, something unexpected happened. The ball started to grow bigger and bigger. Tim was scared and didn't know what to do. The ball was now too big for him to play with. Tim learned that sometimes, things that seem fun can be dangerous.

*中文翻译*

> 一天，蒂姆在自己的房间里发现了一个大箱子。他兴奋极了，想看看里面有什么。
>
> 蒂姆打开箱子，发现里面有个又大又亮的球。他非常开心，拿起球就玩了起来。他把球抛到空中，又伸手接住。他玩了一整天的球。
>
> 可就在这时，意想不到的事发生了。球开始越变越大。蒂姆害怕了，不知道该怎么办。现在这个球太大了，他已经没法玩了。蒂姆明白了，有些看起来好玩的东西，有时候也会很危险。

</details>

<details>
<summary>5. A woman’s dream · 一位女士的梦想 (#687)</summary>

**Shared opening · 共同输入**

> Once upon a time there was a lady who had a big dream. She wanted to carry her dream far away and make it come true.

*开头译文*

> 从前，有一位女士，她有一个远大的梦想。她想把自己的梦想带到远方，让它成真。

**Column Attention · 第 121,106 步**

> So she went to the store and bought a big, heavy box.
> When she got home, she opened the box and started to carry it. She was so excited to see what was inside. She opened the box and found a big, heavy dream. It was so big and heavy that she couldn't carry it.
> The lady was so happy that she had found her dream. She put it in her pocket and carried it with her wherever she went. She was so proud of her dream and she was so happy that she had found it.
> The lady kept her dream safe and never forgot how heavy it was. She was so proud of her dream and she was so happy that she had found it.

*中文翻译*

> 于是她去了商店，买了个又大又重的箱子。
> 回家后，她打开箱子，开始搬它。她十分兴奋，很想看看里面是什么。她打开箱子，发现了一个又大又重的梦想。这个梦想又大又重，她都搬不动了。
> 女士找到了自己的梦想，高兴极了。她把梦想放进口袋，不论去哪里都带着它。她为自己的梦想感到十分骄傲，也为自己找到了它而感到高兴。
> 女士把梦想保管得好好的，始终记得它有多重。她为自己的梦想感到十分骄傲，也为自己找到了它而感到高兴。

**Official · TinyStories-2Layers-33M**

> So she decided to carry it.
>
> The lady walked and walked until she reached a big, dark forest. She was scared, but she kept going. Suddenly, she heard a loud noise. It was a big, scary monster! The monster was so big that the lady was too scared to move.
>
> But then the monster started to talk. It said, "Don't be afraid. I am a friendly monster. I just want to help you carry your dream away."
>
> The lady was surprised. She thought the monster was going to help her. She thanked the monster and they started to carry the dream together.
>
> The lady was so happy. She had a big dream and she was carrying her dream away. She was so happy that she had a new friend.

*中文翻译*

> 于是她决定带着它走。
>
> 这位女士走啊走，来到了一片幽暗的大森林。她很害怕，可还是继续往前走。突然，她听到一声巨响。原来是一只又大又吓人的怪物！怪物实在太大了，女士吓得动弹不得。
>
> 可是这时，怪物开口说话了。它说：“别害怕。我是一只友善的怪物。我只是想帮你把梦想带走。”
>
> 女士很惊讶。她觉得怪物会帮助她。她向怪物道了谢，他们开始一起带着梦想走。
>
> 女士开心极了。她有一个远大的梦想，而且她正带着自己的梦想走向远方。交到了一个新朋友，她真高兴。

</details>

<details>
<summary>6. Holiday decorations · 节日装饰 (#933)</summary>

**Shared opening · 共同输入**

> Once upon a time, there was a little girl named Lucy. She was very excited because her family had decided to decorate their house for the upcoming holiday.

*开头译文*

> 从前，有个小女孩叫露西。她很兴奋，因为家人决定装饰房子，迎接即将到来的节日。

**Column Attention · 第 121,106 步**

> Lucy was so excited that she couldn't wait to start decorating. She grabbed her crayons and started drawing pictures of the bright sunshine and the bright stars.
> When she was done, she stepped back to admire her work. "Look, Mommy!" she said, "I decorated the house for the holiday!"
> Her mom smiled and said, "That's wonderful, sweetheart. You did a great job!"
> Lucy was so proud of herself and couldn't wait to show her family her decorations. She was so excited that she couldn't wait to show them her hard work.

*中文翻译*

> 露西兴奋极了，等不及要开始装饰。她抓起蜡笔，画起了明媚的阳光和明亮的星星。
> 画完以后，她退后几步，欣赏自己的作品。“妈妈，看！”她说，“我把家里装饰好，准备过节啦！”
> 妈妈笑着说：“太棒了，宝贝。你做得真好！”
> 露西为自己感到骄傲，迫不及待地想给家人看看她做的装饰。她兴奋极了，迫不及待地想让他们看看自己的辛苦成果。

**Official · TinyStories-2Layers-33M**

> She wanted to make it look special.
>
> Lucy asked her mom, "Can I decorate the house?" Her mom said, "Yes, you can. But first, you need to find the things you need."
>
> So Lucy went to look for the things she needed. She found a big box, some paper, and some glue. She was very excited to decorate the house.
>
> She put the paper on the floor and started to draw. She used the glue to stick the paper on the walls. She used the glue to make a beautiful picture.
>
> When she was done, she showed it to her family. They all said it was very pretty. Lucy was so proud of her work. She had decorated the house all by herself.

*中文翻译*

> 她想把家里布置得特别一点。
>
> 露西问妈妈：“我可以来装饰房子吗？”妈妈说：“可以呀。不过，你得先找到需要的东西。”
>
> 于是露西去找她需要的东西。她找到了一个大盒子、一些纸和一些胶水。想到能装饰房子，她兴奋极了。
>
> 她把纸放在地板上，开始画画。她用胶水把纸粘到墙上。她用胶水做出了一幅漂亮的画。
>
> 做完以后，她拿给家人看。大家都说很好看。露西为自己的作品感到骄傲。她一个人把房子装饰好了。

</details>

<details>
<summary>7. Tim’s book · 蒂姆的书 (#1159)</summary>

**Shared opening · 共同输入**

> Once upon a time, there was a little boy named Tim. Tim loved to read books.

*开头译文*

> 从前，有个小男孩叫蒂姆。蒂姆很爱看书。

**Column Attention · 第 121,106 步**

> One day, he found a big book with a picture of a volcano. The volcano was very big and had a lot of fire. Tim was very excited to read the book.
> Tim sat down and started to read the book. He saw the volcano and the volcano. He was very happy. But then, he saw a little bird on the ground. The bird was hurt and could not fly. Tim felt sad for the bird.
> Tim wanted to help the bird. He picked it up and took it to his mom. His mom knew just what to do. She put the bird in a safe box and took care of it. Soon, the bird got better and could fly again. Tim was very happy that he could help the bird.

*中文翻译*

> 有一天，他找到了一本大书，上面有一幅火山的图画。那座火山很大，里面有很多火。蒂姆很兴奋，想读这本书。
> 蒂姆坐下来，开始读这本书。他看到了那座火山，还有那座火山。他很开心。可接着，他看见地上有一只小鸟。小鸟受了伤，飞不起来了。蒂姆为小鸟感到难过。
> 蒂姆想帮助小鸟。他把它捧起来，带去找妈妈。妈妈知道该怎么做。她把小鸟放进一个安全的盒子里，照顾着它。没多久，小鸟好起来了，又能飞了。蒂姆很高兴自己帮到了小鸟。

**Official · TinyStories-2Layers-33M**

> One day, he found a big book with a picture of a castle on the cover. He was so excited!
>
> Tim opened the book and started to read. He read about a brave knight who fought a dragon. The knight was very brave and strong. Tim was so happy to learn about the knight.
>
> After a while, Tim got tired and wanted to stop reading. He put the book away and went to bed. The next day, Tim woke up and remembered the knight. He went back to the book and read it again. This time, he was even more excited to learn more about the brave knight.

*中文翻译*

> 有一天，他找到了一本大书，封面上画着一座城堡。他兴奋极了！
>
> 蒂姆打开书，开始读起来。他读到了一个勇敢的骑士与龙搏斗的故事。骑士非常勇敢，也很强壮。蒂姆很高兴能读到这个骑士的事。
>
> 过了一会儿，蒂姆累了，想歇一歇。他把书收起来，上床睡觉了。第二天，蒂姆醒来时想起了那个骑士。他又把书拿出来，重新读了一遍。这一回，想到能多了解一点那位勇敢的骑士，他更兴奋了。

</details>

<details>
<summary>8. A pirate seeks treasure · 海盗寻宝 (#895)</summary>

**Shared opening · 共同输入**

> Once upon a time, there was a pirate who set sail on a great adventure. She was seeking a treasure that was very special, and filled with wonderful things.

*开头译文*

> 从前，有个海盗扬帆出海，开始了一场大冒险。她要寻找一份特别的宝藏，里面装满了奇妙的东西。

**Column Attention · 第 121,106 步**

> The pirate sailed for days, until she came across a beautiful island. She was so excited that she jumped up and down.
> Suddenly, a voice called out from behind her. It was a little girl, who was very scared.
> "What are you doing here?" the little girl asked.
> The pirate smiled and said, "I'm setting a treasure on this island. I'm so glad I found it!"
> The little girl was so happy that she asked if she could help. The pirate said yes and they set off to find the treasure.
> After a long time, they finally found it. The pirate and the little girl were so happy that they had found the treasure. They both hugged each other and the pirate said, "Thank you for helping me find the treasure!"

*中文翻译*

> 海盗在海上航行了好几天，终于遇见了一座美丽的岛屿。她兴奋得又蹦又跳。
> 突然，身后传来一声呼喊。原来是个小女孩，她害怕极了。
> “你在这儿做什么？”小女孩问。
> 海盗笑着说：“我正在把一份宝藏放在这座岛上。我真高兴找到了它！”
> 小女孩高兴极了，问自己能不能帮忙。海盗答应了，她们便一起出发去寻找宝藏。
> 过了很久，她们终于找到了。找到了宝藏，海盗和小女孩都非常开心。她们相互拥抱，海盗说：“谢谢你帮我找到宝藏！”

**Official · TinyStories-2Layers-33M**

> One day, the pirate found a treasure chest. She was so excited and opened it to find a lot of gold coins inside. But then she heard a loud noise. It was a big, scary monster!
>
> The pirate was so scared that she ran away as fast as she could. She ran and ran until she was safe.
>
> The pirate was so relieved that she had escaped. She was so happy that she had found the treasure. She knew that she would never forget this adventure.

*中文翻译*

> 有一天，海盗找到了一个宝箱。她兴奋极了，打开箱子一看，里面有好多金币。这时，她听到了一声巨响。那是一只又大又吓人的怪物！
>
> 海盗害怕极了，撒腿就跑。她跑呀跑，一直跑到安全的地方。
>
> 海盗逃了出来，总算松了口气。她很高兴自己找到了宝藏。她知道自己永远也忘不了这次冒险。

</details>

<details>
<summary>9. Max and Sue go jogging · 麦克斯和苏去慢跑 (#34)</summary>

**Shared opening · 共同输入**

> Once upon a time, there was a sweet dog named Max. Max loved to jog in the park with his friend, a little girl named Sue.

*开头译文*

> 从前，有一只可爱的狗，名叫麦克斯。麦克斯喜欢和朋友苏一起在公园里慢跑，苏是个小女孩。

**Column Attention · 第 121,106 步**

> They would jog and play all day long.
> One day, Max and Sue found a big, red ball. They both wanted to play with it, but there was only one ball. Max said, "I want to play with the ball." Sue said, "No, I want to play with the ball." They both wanted the ball, but there was only one.
> Max and Sue decided to share the ball. They took turns playing with it. They had so much fun together. They learned that sharing is better than fighting. And they were happy friends again.

*中文翻译*

> 他们常常一整天都在慢跑、玩耍。
> 有一天，麦克斯和苏找到了一个大红球。他们两个都想玩，可球只有一个。麦克斯说：“我想玩这个球。”苏说：“不，我想玩这个球。”他们两个都想要球，可球只有一个。
> 麦克斯和苏决定一起分享这个球。他们轮流玩。他们在一起玩得非常开心。他们明白了，分享比争抢好。他们又成了一对快乐的朋友。

**Official · TinyStories-2Layers-33M**

> They would jog together every day, and Max would always bring Sue a treat.
>
> One day, while they were jogging, Max saw a big, red ball. He wanted to play with it, but it was too big for him. Max tried to push the ball with his nose, but it was too heavy. Sue saw Max and wanted to help.
>
> Sue had an idea. She found a small stick and used it to push the ball. The ball rolled and rolled until it hit a tree. The tree shook, and a big, yummy bone fell down. Max and Sue were so happy. They shared the bone and had a fun day jogging and playing together.

*中文翻译*

> 他们每天都一起慢跑，麦克斯总会给苏带点好吃的。
>
> 有一天，他们正慢跑着，麦克斯看见了一个大红球。他想玩那个球，可球对他来说太大了。麦克斯试着用鼻子推球，可球太重了。苏看见了麦克斯，想帮他。
>
> 苏有了个主意。她找到一根小棍子，用它去推球。球滚啊滚，直到撞上一棵树。树晃了晃，一根又大又香的骨头掉了下来。麦克斯和苏高兴极了。他们一起分享了那根骨头，一块儿慢跑、一块儿玩，开心地过了一天。

</details>

<details>
<summary>10. Three-year-old Lucy · 三岁的露西 (#1014)</summary>

**Shared opening · 共同输入**

> Once upon a time there was a little girl named Lucy. She was only three years old.

*开头译文*

> 从前，有个小女孩叫露西。她只有三岁。

**Column Attention · 第 121,106 步**

> One day, Lucy was playing in her room when she noticed something strange. She saw a big, scary spider! She was so scared that she started to cry.
> Her mom came in and saw what was happening. She quickly grabbed a broom and started to chase the spider away. Lucy watched as the spider flew away.
> After the spider was gone, Lucy's mom hugged her and said, "Don't be scared, Lucy. Everything is okay." Lucy felt much better and smiled.
> The next day, Lucy was playing in her room again. She was so happy that she forgot all about the scary spider. She was so glad that she had her mom to help her.

*中文翻译*

> 有一天，露西正在自己的房间里玩，忽然发现了奇怪的东西。她看见了一只又大又吓人的蜘蛛！她吓得哭了起来。
> 妈妈走了进来，看见了眼前的情形。她连忙抓起一把扫帚，开始赶蜘蛛。露西看着蜘蛛飞走了。
> 蜘蛛走后，妈妈抱住露西，说：“别怕，露西。没事了。”露西感觉好多了，露出了笑容。
> 第二天，露西又在自己的房间里玩。她很开心，把那只吓人的蜘蛛忘得一干二净。她真高兴有妈妈来帮助她。

**Official · TinyStories-2Layers-33M**

> One day, Lucy was playing in her room when she heard a loud noise. She looked around and saw a big, scary monster!
>
> Lucy was very scared and started to cry. She ran to her mom and dad and told them what had happened. Her mom and dad were very brave and said, "Don't worry, Lucy. We will protect you."
>
> The monster was very big and very scary. It had big teeth and claws. Lucy was so scared that she ran to her mom and dad. They hugged her and said, "It's okay, Lucy. We will protect you."
>
> The monster went away and Lucy felt safe. She was so happy that her mom and dad were there to protect her. From that day on, Lucy was never scared of monsters again.

*中文翻译*

> 有一天，露西正在自己的房间里玩，忽然听到一声巨响。她四下看了看，看见了一只又大又吓人的怪物！
>
> 露西害怕极了，哭了起来。她跑去找爸爸妈妈，把刚才的事告诉了他们。爸爸妈妈都很勇敢，说：“别担心，露西。我们会保护你的。”
>
> 怪物很大，也很吓人。它长着大牙齿和大爪子。露西害怕极了，跑去找爸爸妈妈。他们抱住她说：“没事的，露西。我们会保护你的。”
>
> 怪物走了，露西觉得安全了。她很高兴爸爸妈妈在这里保护她。从那天起，露西再也不怕怪物了。

</details>
