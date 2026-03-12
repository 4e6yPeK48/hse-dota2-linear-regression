# Dataset Description

В этом соревновании мы будем работать с датасетом матчей из популярной и легендарной игры DotA2 за 2024 год. Заранее приносим извинения перед теми, кто незнаком с этой проклятой игрой, по всей видимости, чтобы преуспеть в этом соревновании, вам так или иначе придется с ней познакомиться

Dota 2 является комбинацией RTS и RPG. Игроки делятся на две конкурирующие команды (силы Света и силы Тьмы), каждая из которых содержит до пяти игроков. Главной целью игры является уничтожение вражеского Древнего и защита своего. Древних защищают по три башни на каждой стороне. Каждый игрок управляет героем, стратегически мощной единицей с уникальными способностями и характеристиками, улучшаемыми со временем. Герой может получать опыт для повышения своего уровня, зарабатывать золото, покупать и собирать предметы, которые усиливают его. Каждый игрок постоянно получает небольшое количество золота, а также зарабатывает его убийством крипов, героев и разрушением строений.

В Dota 2 сделан сильный упор на тактику и командную работу, а стратегия зачастую завязана на скоростном наборе мощности, оптимальном выборе предметов и порядке улучшения способностей.

Ваша цель - понять, можем ли мы воспользоваться всей мощью линейных моделе машинного обучения, чтобы предсказать исход матча

Очень краткое описание игры:

    Dota 2 - это командная игра, в которой принимает участие 5 игроков со стороны Radiant и 5 игроков со стороны Dire;
    каждый из игроков выбирает своего героя, все герои в одной игре разные, у каждого героя есть ряд атрибутов, которые сильно отличают его от других;
    цель игроков - снести главную постройку вражеской стороны (в простонародье - трон);
    игроки могут зарабатывать деньги, убивать персонажей вражеской команды, чтобы становиться сильнее и легче снести этот самый трон;
    игра всегда заканчивается победой одной стороны, может идти от 0 минут до бесконечности.

Наша целевая переменная - radiant_win, мы будем предсказывать, победили ли силы Света, либо же силы Тьмы

Задумка такова, что тестировочные данные содержат матчи, которые только начались, тогда как тренировочные матчи уже закончены, поэтому данные слегка отличаются на двух выборках

Данные включают в себя следующие датафреймы:

1) matches_df_train.csv - тренировочные данные матчей:
   - match_id - айди матча (деанонимизирован, можете даже не пытаться)
   - date - дата, когда был сыгран матч
   - region - регион, где был проведен матч
   - game_mode - режим матча, в игре их доступно несколько
   - duration - длительность матча
   - radiant_win - победа команды сил Света и наша целевая переменная

2) matches_df_test.csv - тестовые данные матчей:
   - match_id - айди матча (деанонимизирован, можете даже не пытаться)
   - date - дата, когда был сыгран матч
   - region - регион, где был проведен матч
   - game_mode - режим матча, в игре их доступно несколько

3) player_df.csv - данные игроков, участвовавших в матче:
   - player_slot - слот, который занял игрок, всего их 10 в каждом матче, принимает значение 0-4 и 128-132
   - account_id - аккаунт игрока
   - hero_id - герой, на котором играл игрок
   - kills - количество убийств, которое совершил игрок
   - deaths - количество смертей игрока
   - assists - количество ассистов (в игре), которые сделал игрок
   - gold - сколько золота заработал игрок
   - last_hits - сколько вражеских крипов добил игрок
   - denies - сколько союзных крипов добил игрок
   - gold_per_min - сколько золота в минуту зарабатывал игрок в течение матча
   - xp_per_min - сколько опыта в минуту зарабатывал игрок в течение матча
   - hero_damage - урон, который игрок нанес по другим героям
   - tower_damage - урон, который игрок нанес по вражеским постройкам
   - match_id - айди матча

4) dota_adv.csv - данные графиков преимущества команд:
    - match_id - айди матча
    - radiant_xp_adv - график преимущества по опыту команды сил Света
    - radiant_gold_adv - график преимущества по золоту команды сил Света

5) Constants.Heroes.csv - данные по героям игры:
   - id - айди героя
   - name - имя героя
   - primary_attr - главный атрибут героя
   - attack_type - тип атаки героя
   - roles - роли, которые этот герой может принимать в игре
   - base_health - базовое количество здоровья, с которым начинает герой
   - base_health_regen - базовое количество здоровья, которое персонаж восстанавливает в секунду и куча прочей информации, которую вы можете найти в опциональных данных ниже

6) Опциональные данные вы можете тащить откуда угодно, в частности есть хороший датасет про матчей, где данные хорошо почищены, но имейте в виду, что киберспортивная сцена отличается от игр простых смертных. С другой стороны, там много хороших константных датафреймов, которые вы точно можете использовать в качестве дополнительных признаков. Если вы найдете что-то еще, тоже можете этим воспользоваться

---

# Инфо о датафреймах

matches_df_train
```txt
<class 'pandas.DataFrame'>
RangeIndex: 641090 entries, 0 to 641089
Data columns (total 7 columns):
 #   Column       Non-Null Count   Dtype  
---  ------       --------------   -----  
 0   match_id     641090 non-null  int64  
 1   date         641090 non-null  str    
 2   region       641090 non-null  str    
 3   game_mode    641090 non-null  int64  
 4   duration     641090 non-null  int64  
 5   radiant_win  641090 non-null  bool   
 6   avg_mmr      472334 non-null  float64
dtypes: bool(1), float64(1), int64(3), str(2)
memory usage: 30.0 MB
None

---

match_id,date,region,game_mode,duration,radiant_win,avg_mmr
1,2024-02-12,Europe West,4,2625,false,3519.7
2,2024-04-08,South Africa,2,7526,true,2330.9
3,2024-06-16,SE Asia,1,2831,true,1579.6
```

matches_df_test
```txt
<class 'pandas.DataFrame'>
RangeIndex: 59748 entries, 0 to 59747
Data columns (total 5 columns):
 #   Column     Non-Null Count  Dtype  
---  ------     --------------  -----  
 0   match_id   59748 non-null  int64  
 1   date       59748 non-null  str    
 2   region     59748 non-null  str    
 3   game_mode  59748 non-null  int64  
 4   avg_mmr    44504 non-null  float64
dtypes: float64(1), int64(2), str(2)
memory usage: 2.3 MB
None

---

match_id,date,region,game_mode,avg_mmr
8,2024-12-01,China,1,2305.0
29,2024-12-17,Europe West,22,
34,2024-12-19,Europe West,22,2278.5
```

player_df
```txt
<class 'pandas.DataFrame'>
RangeIndex: 7650825 entries, 0 to 7650824
Data columns (total 14 columns):
 #   Column        Dtype  
---  ------        -----  
 0   player_slot   int64  
 1   account_id    int64  
 2   hero_id       int64  
 3   kills         float64
 4   deaths        float64
 5   assists       float64
 6   gold          float64
 7   last_hits     float64
 8   denies        float64
 9   gold_per_min  float64
 10  xp_per_min    float64
 11  hero_damage   float64
 12  tower_damage  float64
 13  match_id      int64  
dtypes: float64(10), int64(4)
memory usage: 817.2 MB
None

---

player_slot,account_id,hero_id,kills,deaths,assists,gold,last_hits,denies,gold_per_min,xp_per_min,hero_damage,tower_damage,match_id
130,10111871,5,3.0,8.0,15.0,2971.0,55.0,3.0,291.0,390.0,7431.0,146.0,215380
130,43341844,3,3.0,9.0,3.0,1245.0,25.0,3.0,238.0,346.0,4187.0,34.0,185234
130,72157343,53,9.0,6.0,20.0,4544.0,226.0,1.0,583.0,704.0,9406.0,2375.0,573078
```

dota_adv
```txt
<class 'pandas.DataFrame'>
RangeIndex: 767822 entries, 0 to 767821
Data columns (total 3 columns):
 #   Column            Non-Null Count   Dtype
---  ------            --------------   -----
 0   match_id          767822 non-null  int64
 1   radiant_gold_adv  767822 non-null  str  
 2   radiant_exp_adv   767822 non-null  str  
dtypes: int64(1), str(2)
memory usage: 17.6 MB
None

---

match_id,radiant_gold_adv,radiant_exp_adv
526846,"[   0  159  452 1904 2100 3290 3290 3290 3290 3859 3859 3087 3087 3849 5342 5342]","[   0   68  658 1397 1435 2118 2118 1923 1923 1923 2494 3772 3734 4661 4661 3311]"
511496,"[   0 -151 -141   12 -165 -151 -151    4  377  300 1222 2130 2130 2130 3698 3698]","[   0    1 -136  243 -270   -8   -8 -169 -169  186  931  931  931  201  201  201]"
90272,[],[]
```

constants_heroes
```txt
<class 'pandas.DataFrame'>
RangeIndex: 126 entries, 0 to 125
Data columns (total 34 columns):
 #   Column             Non-Null Count  Dtype  
---  ------             --------------  -----  
 0   Unnamed: 0         126 non-null    int64  
 1   id                 126 non-null    int64  
 2   name               126 non-null    str    
 3   primary_attr       126 non-null    str    
 4   attack_type        126 non-null    str    
 5   roles              126 non-null    str    
 6   img                126 non-null    str    
 7   icon               126 non-null    str    
 8   base_health        126 non-null    int64  
 9   base_health_regen  125 non-null    float64
 10  base_mana          126 non-null    int64  
 11  base_mana_regen    126 non-null    float64
 12  base_armor         126 non-null    int64  
 13  base_mr            126 non-null    int64  
 14  base_attack_min    126 non-null    int64  
 15  base_attack_max    126 non-null    int64  
 16  base_str           126 non-null    int64  
 17  base_agi           126 non-null    int64  
 18  base_int           126 non-null    int64  
 19  str_gain           126 non-null    float64
 20  agi_gain           126 non-null    float64
 21  int_gain           126 non-null    float64
 22  attack_range       126 non-null    int64  
 23  projectile_speed   126 non-null    int64  
 24  attack_rate        126 non-null    float64
 25  base_attack_time   126 non-null    int64  
 26  attack_point       126 non-null    float64
 27  move_speed         126 non-null    int64  
 28  turn_rate          44 non-null     float64
 29  cm_enabled         126 non-null    bool   
 30  legs               126 non-null    int64  
 31  day_vision         126 non-null    int64  
 32  night_vision       126 non-null    int64  
 33  localized_name     126 non-null    str    
dtypes: bool(1), float64(8), int64(18), str(7)
memory usage: 32.7 KB
None

---

"","id","name","primary_attr","attack_type","roles","img","icon","base_health","base_health_regen","base_mana","base_mana_regen","base_armor","base_mr","base_attack_min","base_attack_max","base_str","base_agi","base_int","str_gain","agi_gain","int_gain","attack_range","projectile_speed","attack_rate","base_attack_time","attack_point","move_speed","turn_rate","cm_enabled","legs","day_vision","night_vision","localized_name"
0,1,"npc_dota_hero_antimage","agi","Melee","['Carry', 'Escape', 'Nuker']","/apps/dota2/images/dota_react/heroes/antimage.png?","/apps/dota2/images/dota_react/heroes/icons/antimage.png?",120,1,75,0,1,25,29,33,19,24,12,1.6,2.8,1.8,150,0,1.4,100,0.3,310,"",True,2,1800,800,"Anti-Mage"
1,2,"npc_dota_hero_axe","str","Melee","['Initiator', 'Durable', 'Disabler', 'Carry']","/apps/dota2/images/dota_react/heroes/axe.png?","/apps/dota2/images/dota_react/heroes/icons/axe.png?",120,2.5,75,0,0,25,30,34,25,20,18,2.8,1.7,1.6,150,900,1.7,100,0.4,315,"",True,2,1800,800,"Axe"
2,3,"npc_dota_hero_bane","all","Ranged","['Support', 'Disabler', 'Nuker', 'Durable']","/apps/dota2/images/dota_react/heroes/bane.png?","/apps/dota2/images/dota_react/heroes/icons/bane.png?",120,0.25,75,0,1,25,-1,5,23,23,23,2.7,2.7,2.7,400,900,1.7,100,0.3,305,"",True,4,1800,1200,"Bane"
```
