# Jak korzystać z Głosu Klienta

Głos Klienta czyta polskie opinie o produkcie i pokazuje, co klienci chwalą, a na co narzekają, w pięciu tematach:
**jakość**, **zgodność z opisem**, **cena**, **dostawa** i **obsługa klienta**. Do każdego tematu podaje cytaty
z opinii, a model językowy (LLM) pisze krótki raport dla menedżera. Aplikacja porównuje też cztery metody analizy,
od prostego słownika po LLM.

Opinie o produktach pochodzą z Ceneo.pl, a do porównania metod służy publiczny zbiór Allegro Reviews.
Jak uruchomić aplikację, opisuje [README](../README.md). Liczby w tym tutorialu dotyczą wyników zapisanych
w repozytorium (LLM: `gemma4:12b`).

## 1. Produkt

![Produkt](img/product.png)

Wybierz z listy pod tytułem jeden z 10 produktów demo z Ceneo. Dla każdego aplikacja przeanalizowała pierwszą
stronę opinii, czyli zwykle 10 opinii w kolejności wybranej przez Ceneo.

- **Linijka z liczbami**: ile opinii przeanalizowano i ile ma produkt na Ceneo (link prowadzi do produktu), średnia
  ocena tych opinii, w nawiasie średnia wszystkich opinii z Ceneo, i ile opinii jest negatywnych (poniżej 3★).
- **Raport dla menedżera**: jedno zdanie o odbiorze produktu, zalety i rzeczy do poprawy. Pisze go LLM
  wyłącznie na podstawie tematów i cytatów z opinii. Gdy nikt niczego nie krytykuje, lista „Co poprawić” jest pusta.
- **Tematy**: przełącznik „Źródło tematów” wybiera metodę – **LLM** albo **Słowa kluczowe**. Wykres pokazuje, ile
  opinii chwali (zielone, w prawo) lub krytykuje (pomarańczowe, w lewo) każdy temat. Pod wykresem jest liczba
  wzmianek o tematach według obu metod, a niżej rozwijane sekcje z cytatami dla tematów, o których ktoś pisze.

**Spróbuj:**

1. Zostań przy lodówce Gorenje (10 z 34 opinii, 2 negatywne). W „Co poprawić” raport wymienia jakość wykonania,
   niezawodność i obsługę klienta. Na wykresie najwięcej skarg dotyczy jakości (4 opinie). Rozwiń „Jakość”:
   klienci piszą np. „gwinty na sruby zle spasowane”.
2. Przełącz „Źródło tematów” na **Słowa kluczowe**. Ta metoda znajduje tu tylko 3 wzmianki o tematach (LLM – 10).
   Zdanie liczy się dla tematu tylko wtedy, gdy pada w nim słowo z listy (np. „sklep”, „reklamac”) i gdy słownik
   wydźwięku daje mu ocenę różną od zera. Rozwiń „Obsługa klienta”: jako pochwałę metoda zapisała zdanie o lodówce
   z wgniecionym bokiem i reklamacji, bo słownik ocenia dodatnio słowa „tyle” i „pierwszy”.
3. Wybierz odkurzacz Jigoo C200 (same wysokie oceny: 9 opinii 5★ i jedna 4,5★). W „Co poprawić” jest tylko jedna
   uwaga, a klienci chwalą głównie cenę.

## 2. Analiza na żywo

![Analiza na żywo](img/live.png)

Tu wklejasz link do dowolnego produktu na Ceneo. Aplikacja pobiera stronę produktu i liczy wszystko od nowa
dla opinii z jej pierwszej strony: cztery metody, tematy i raport. Wynik wygląda tak samo jak na ekranie Produkt.

- Działa tylko przy lokalnym uruchomieniu, z kartą graficzną i Ollamą. Bez nich (np. w Dockerze) ekran wyjaśnia,
  czego brakuje, i pokazuje zapisane wcześniej analizy trzech produktów: smartfonu, słuchawek i robota sprzątającego
  (zrzut wyżej). Nad wynikiem jest data analizy i czas, jaki zajęła.
- Kolejne strony opinii Ceneo otwiera tylko w przeglądarce, po automatycznym sprawdzeniu, czy to nie bot,
  więc analizujemy tylko pierwszą stronę.
- Analiza 10 opinii trwa kilkanaście sekund. Pierwsza po dłuższej przerwie trwa ok. 45 s, bo trzeba wczytać modele.

**Spróbuj:** wklej przykładowy link spod pola (Apple iPhone 15 256GB) i kliknij **Analizuj** albo wybierz jego zapisaną
analizę. Zobaczysz 10 z 49 opinii ze średnią 4,6★. Raport wskaże jako problem zgodność z opisem i faktury – w jednej
opinii telefon według rachunku był używany, a sklep nie wystawił faktury VAT. W zapisanej analizie robota
Dreame X50 Ultra Complete są dwie opinie po 0,5★: w jednej klientka dostała uszkodzony egzemplarz, w drugiej robot
zepsuł się po dwóch tygodniach, a reklamacja to „droga przez mękę”, bez infolinii.

**Ograniczenie LLM:** porównuj zalety z raportu z wykresem tematów. Zdarza się, że model wymienia jako zaletę
temat, który więcej opinii krytykuje, niż chwali. Raport warto czytać razem z liczbami i cytatami.

## 3. Porównanie metod

![Porównanie metod](img/comparison.png)

Cztery metody oceniają sentyment tych samych 1006 opinii z części testowej zbioru Allegro Reviews. Prawdą jest
ocena klienta: poniżej 3★ to opinia negatywna, 3★ neutralna, powyżej 3★ pozytywna.

Nagłówek podaje wniosek: do oceny wydźwięku wystarczy klasyczne ML, a LLM opłaca się do tematów i skarg.
W tabeli wyróżnione są dwie metody, których dotyczy wniosek:

| Metoda | Trafność | Czas na 1000 opinii | Koszt przez API na 1000 opinii |
|---|---|---|---|
| Słownik wydźwięku | 49,8% | 1 s | – |
| Klasyczne ML (TF-IDF) | 73,2% | poniżej 1 s | – |
| Gotowy model (Hugging Face) | 67,4% | 9 s | – |
| LLM | 72,2% | 18 min | 0,36–1,47 zł |

**Jak czytać wyniki:**

- TF-IDF uczony na polskich opiniach ocenia wydźwięk równie dobrze jak LLM i liczy 1000 opinii w niecałą sekundę
  zamiast 18 minut.
- Gotowy model z Hugging Face jest wielojęzyczny i nie był uczony na polskich opiniach, dlatego wypada słabiej.
- Wszystkie metody działały lokalnie, bez opłat. Koszt przez API to szacunek: tokeny zużyte przez LLM razy ceny
  trzech tanich modeli w chmurze.
- LLM opłaca się tam, gdzie klasyczne ML nie pomoże: jako jedyny podaje tematy i cytaty. Linijka pod tabelą podaje
  wynik ręcznej oceny 50 losowych opinii – tematy są poprawne w 70% opinii dla LLM i w 30% dla słów kluczowych.
  LLM najlepiej wyłapuje też opinie negatywne (F1 0,84, klasyczne ML 0,76).

Zwinięta sekcja **Szczegóły** wyjaśnia miary i pokazuje resztę wyników:

- **Miary**: trafność bywa myląca – metoda, która zawsze mówi „pozytywna”, ma 53% trafności. Dlatego liczymy też
  F1 makro, w którym każda klasa liczy się tak samo (dla takiej metody 0,23). F1 makro: słownik wydźwięku 0,37,
  klasyczne ML 0,63, gotowy model 0,59, LLM 0,65.
- **Które opinie sprawiają kłopot**: F1 osobno dla każdej klasy. Najtrudniejsze są opinie neutralne (3★): klient
  pisze o zaletach i wadach naraz.
- **Wzmianki o tematach**: LLM znajduje więcej wzmianek o każdym temacie niż słowa kluczowe, np. o jakości 667
  zamiast 328 na 1006 opinii. Więcej wzmianek nie znaczy lepiej – poprawność pokazuje ręczna ocena.
- **Modele i ceny**: nazwy modeli, karta graficzna i linki do cenników.

## 4. Opinie

![Opinie](img/reviews.png)

Opinie produktów demo z Ceneo z werdyktem każdej metody. Pomyłki (werdykt inny niż ocena klienta) są zaznaczone
kolorem. Pod tabelą, w sekcji **Wybrana opinia**, jest cała opinia z nazwą produktu (link do Ceneo) i tematami
znalezionymi przez słowa kluczowe i przez LLM. Dopóki nie klikniesz wiersza, widać pierwszy.

Przełącznik **Pokaż** filtruje tabelę:

- **Wszystkie**: 100 opinii,
- **Metody się nie zgadzają**: 52 opinie, w których co najmniej jedna metoda ma inne zdanie,
- **Słownik się myli, LLM nie** (widok domyślny): 29 opinii, w których słownik wydźwięku się pomylił, a LLM nie.

**Spróbuj:** kliknij czwarty wiersz („Bardzo dobra jakość wykonania…”, 5★, ekspres De'Longhi). Słownik wydźwięku
uznał opinię za negatywną. Powód: słowo „dobra” sprowadził do rzeczownika „dobro”, którego nie ma w słowniku,
a „wykonania” do „wykonać”, które ma w słowniku ocenę −2. Słowa kluczowe biorą wydźwięk z tego samego słownika,
więc zapisały krytykę jakości. LLM rozumie sens zdania i widzi pochwałę jakości.

## Słowniczek

| Pojęcie | Znaczenie |
|---|---|
| Sentyment | Wydźwięk opinii: negatywna, neutralna albo pozytywna |
| Słownik wydźwięku | Lista polskich słów z oceną od −2 do 2 (IPI PAN); ocena opinii to suma ocen jej słów |
| Słowa kluczowe | Tania metoda tematów bez LLM: listy początków słów dla każdego tematu (np. „dostaw”, „kurier”, „paczk” dla dostawy). Zdanie z takim słowem to wzmianka o temacie, jeśli słownik wydźwięku daje mu ocenę różną od zera; znak oceny decyduje, czy to pochwała, czy skarga |
| Klasyczne ML (TF-IDF) | Model uczony na 9 577 opiniach z Allegro: uczy się, jakie słowa i pary słów pojawiają się przy danej ocenie |
| Gotowy model (Hugging Face) | Sieć neuronowa wytrenowana przez kogoś innego na opiniach o produktach, pobierana za darmo |
| LLM | Duży model językowy; tu działa lokalnie i oprócz sentymentu znajduje tematy i cytaty |
| Trafność | Jaka część opinii dostała dobrą ocenę |
| F1 makro | Średnia F1 z trzech klas; każda klasa liczy się tak samo, więc rzadsze opinie neutralne też mają znaczenie |
| Token | Kawałek tekstu, od którego liczy się cenę w płatnych API LLM |
| Cytat dosłowny | Cytat z LLM, który rzeczywiście jest w opinii; pozostałe aplikacja pomija |
