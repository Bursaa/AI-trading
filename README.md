# AI-Traiding

Eksperyment z TensorFlow/Keras i historycznymi świecami BTC/USDT z Binance.
Skrypt `gen_data.py` pobiera dane do `data.txt`, a `main.py` przygotowuje
okna danych i zawiera kod treningu oraz oceny modelu.

## Ważne: klucze i stan projektu

W `gen_data.py` i `main.py` znajdują się zapisane bezpośrednio w kodzie dane
dostępowe Binance. **Nie publikuj ani nie uruchamiaj tych plików z tymi
danymi.** Unieważnij lub zmień klucze w Binance, a następnie usuń je z kodu
i sprawdź ewentualną historię Git. Sam `.gitignore` nie usuwa sekretów
z plików źródłowych ani wcześniejszych commitów.

Kod treningowy wymaga poprawek przed uruchomieniem: m.in. liczba neuronów
jednej z warstw jest wyliczana jako liczba zmiennoprzecinkowa, a nazwa
funkcji straty zawiera literówkę. Ponadto dołączony `data.txt` ma mniej
wierszy niż wynosi zakres wykorzystywany przez skrypt. Projekt nie jest
zweryfikowanym modelem ani gotowym systemem transakcyjnym.

## Zależności

Projekt wymaga Pythona 3 oraz `python-binance`, `pandas`, `numpy`,
`tensorflow` i `matplotlib`. Nie ma przypiętych wersji bibliotek, więc
może być konieczne dobranie zgodnego środowiska:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install python-binance pandas numpy tensorflow matplotlib
```

Po usunięciu danych dostępowych i poprawieniu kodu można osobno użyć
`python gen_data.py` do pobrania danych i `python main.py` do eksperymentu.
Pobieranie wymaga internetu. Przed ponownym uruchomieniem sprawdź też,
jakie pliki modelu mają zostać zapisane lub nadpisane.

## Pliki

| Plik | Rola |
| --- | --- |
| `gen_data.py` | Pobieranie świec BTC/USDT i zapis danych. |
| `data.txt` | Dołączone dane w formacie CSV. |
| `main.py` | Przygotowanie danych, model, trening i wykres wyników. |

Materiał ma charakter edukacyjny i nie stanowi porady inwestycyjnej.
