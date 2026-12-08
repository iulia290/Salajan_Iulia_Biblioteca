using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;
using System.Net.Http.Json;
using System.Text.Json;

// 1. Init contextului ML
var ml = new MLContext(seed: 1);


// 2. Incarcarea datelor
IDataView data = ml.Data.LoadFromTextFile<BookRating>(
    "book-ratings.csv",
    hasHeader: true,
    separatorChar: ',');


// 3. Conversia datelor in lista
var ratings = ml.Data
    .CreateEnumerable<BookRating>(data, reuseRowObject: false)
    .ToList();


// 4. Data profiling
Console.WriteLine("=== DATA PROFILING ===");

Console.WriteLine($"Evaluari: {ratings.Count}");
Console.WriteLine($"Cititori: {ratings.Select(r => r.UserId).Distinct().Count()}");
Console.WriteLine($"Carti: {ratings.Select(r => r.BookId).Distinct().Count()}");

Console.WriteLine($"Nota minima: {ratings.Min(r => r.Rating)}");
Console.WriteLine($"Nota maxima: {ratings.Max(r => r.Rating)}");
Console.WriteLine($"Nota medie: {ratings.Average(r => r.Rating):0.00}");


// 5. Data validation
var invalidRatings = ratings.Count(r =>
    !float.IsFinite(r.Rating) ||
    r.Rating < 1 || r.Rating > 5);

var duplicates = ratings.Count - ratings
    .Select(r => new { r.UserId, r.BookId })
    .Distinct()
    .Count();

Console.WriteLine("\n=== DATA VALIDATION ===");

Console.WriteLine($"Evaluari invalide: {invalidRatings}");
Console.WriteLine($"Perechi duplicate: {duplicates}");


// 6. Train/Test Split
var split = ml.Data.TrainTestSplit(data, testFraction: 0.2);

var trainRatings = ml.Data
    .CreateEnumerable<BookRating>(
        split.TrainSet, reuseRowObject: false)
    .ToList();

var testRatings = ml.Data
    .CreateEnumerable<BookRating>(
        split.TestSet, reuseRowObject: false)
    .ToList();

Console.WriteLine("\n=== TRAIN/TEST SPLIT ===");

Console.WriteLine($"Train set: {trainRatings.Count}");
Console.WriteLine($"Test set: {testRatings.Count}");

Console.WriteLine($"Train: {(double)trainRatings.Count / ratings.Count:P2}");
Console.WriteLine($"Test: {(double)testRatings.Count / ratings.Count:P2}");


// 7. Verificarea setului de test
var knownUsers = trainRatings
    .Select(r => r.UserId).ToHashSet();

var knownBooks = trainRatings
    .Select(r => r.BookId).ToHashSet();

Console.WriteLine("\n=== SPLIT VALIDATION ===");

Console.WriteLine($"Cititori necunoscuti in test: {testRatings.Select(r => r.UserId)
    .Distinct().Count(id => !knownUsers.Contains(id))}");

Console.WriteLine($"Carti necunoscute in test: {testRatings.Select(r => r.BookId)
    .Distinct().Count(id => !knownBooks.Contains(id))}");


// 8. C1 - Matrix Factorization
var options = new MatrixFactorizationTrainer.Options
{
    MatrixColumnIndexColumnName = "UserKey",
    MatrixRowIndexColumnName = "BookKey",
    LabelColumnName = "Label",
    NumberOfIterations = 20,
    ApproximationRank = 16
};

var pipeline = ml.Transforms.Conversion
    .MapValueToKey("UserKey", "UserId")
    .Append(ml.Transforms.Conversion
        .MapValueToKey("BookKey", "BookId"))
    .Append(ml.Recommendation().Trainers
        .MatrixFactorization(options));

// Antrenarea modelului
ITransformer model = pipeline.Fit(split.TrainSet);

// Predictii pe setul de test
var predictions = model.Transform(split.TestSet);

// Evaluare preliminara
var metrics = ml.Regression.Evaluate(predictions);

Console.WriteLine("\n=== C1 - MATRIX FACTORIZATION ===");
Console.WriteLine($"RMSE = {metrics.RootMeanSquaredError:0.00}");
Console.WriteLine($"R2 = {metrics.RSquared:0.00}");



// 9. Evaluare Precision@K
const int k = 5;
const float relevanceThreshold = 4;

// Motor predictie
var engine = ml.Model
    .CreatePredictionEngine<BookRating, BookRatingPrediction>(model);

// Catalogul de carti cunoscute de model
var allBookIds = knownBooks.OrderBy(id => id).ToList();

var precisionsC1 = new List<double>();

foreach (var userGroup in testRatings.GroupBy(r => r.UserId))
{
    var userId = userGroup.Key;

    // Cartile deja evaluate in train
    var seenBooks = trainRatings
        .Where(r => r.UserId == userId)
        .Select(r => r.BookId)
        .ToHashSet();

    // Cartile relevante din test
    var relevantBooks = userGroup
        .Where(r => r.Rating >= relevanceThreshold)
        .Select(r => r.BookId)
        .ToHashSet();

    // Cartile candidate pentru recomandare
    var candidates = allBookIds
        .Where(id => !seenBooks.Contains(id))
        .ToList();

    // Selectarea cititorilor eligibili
    if (!knownUsers.Contains(userId) ||
        relevantBooks.Count == 0 ||
        candidates.Count < k)
        continue;

    // Generare recomandari
    var recommendations = candidates
        .Select(bookId => new
        {
            BookId = bookId,
            Score = engine.Predict(new BookRating
            {
                UserId = userId,
                BookId = bookId
            }).Score
        })
        .OrderByDescending(r => r.Score)
        .ThenBy(r => r.BookId)
        .Take(k)
        .ToList();

    // Calcularea preciziei/ cititor
    int hits = recommendations.Count(r =>
        relevantBooks.Contains(r.BookId));

    double precision = (double)hits / k;

    precisionsC1.Add(precision);
}

// Precizia medie pentru toti cititorii eligibili
double precisionC1 = precisionsC1.Average();

Console.WriteLine("\n=== C1 - PRECISION ===");
Console.WriteLine($"Cititori evaluati: {precisionsC1.Count}");
Console.WriteLine($"Precision@{k}: {precisionC1:P2}");



// C2 - Content-Based Filtering

// 1.Data ingestion
using var httpClient = new HttpClient();

var catalog = await httpClient
    .GetFromJsonAsync<List<CatalogBook>>(
        "https://localhost:7006/api/v2/books/catalog") ?? throw new Exception("Catalogul nu a putut fi incarcat.");

Console.WriteLine("\n=== C2 - DATA PREPARATION ===");
Console.WriteLine($"Carti in catalog: {catalog.Count}");

// 2. Data validation
var validBooks = catalog
    .Where(b => !string.IsNullOrWhiteSpace(b.Description))
    .ToList();

var invalidBooks = catalog
    .Where(b => string.IsNullOrWhiteSpace(b.Description))
    .ToList();

Console.WriteLine($"Carti cu descrieri: {validBooks.Count}");
Console.WriteLine($"Carti fara descrieri: {invalidBooks.Count}");

foreach (var book in invalidBooks)
{
    Console.WriteLine($"Descriere lipsa: ID={book.BookId}, {book.Title}");
}

// 3. Data integration
var catalogIds = validBooks
    .Select(b => (float)b.BookId)
    .ToHashSet();

// Carti din train fara descrieri disponibile
var missingBooks = knownBooks
    .Except(catalogIds)
    .ToList();

// Carti cu descrieri, dar necunoscute modelului C1
var newBooks = validBooks
    .Where(b => !knownBooks.Contains((float)b.BookId))
    .ToList();

Console.WriteLine($"Carti cunoscute in C1: {knownBooks.Count}");
Console.WriteLine($"Carti C1 fara descrieri: {missingBooks.Count}");

foreach (var id in missingBooks)
{
    Console.WriteLine($"BookId fara descriere: {id}");
}

Console.WriteLine($"Carti valide necunoscute in C1: {newBooks.Count}");

foreach (var book in newBooks)
{
    Console.WriteLine($"Carte noua: {book.BookId} - {book.Title}");
}

// 4. Embedding caching

var cacheKey = JsonSerializer.Serialize(new
{
    model = "bge-m3",
    books = validBooks.Select(b => new
    {
        b.BookId,
        b.Description
    }).OrderBy(b => b.BookId)
});

string cachePath = "book-embeddings.json";
string cacheKeyPath = "book-embeddings-key.json";

Dictionary<float, float[]> bookEmbeddings;

if (File.Exists(cachePath) &&
    File.Exists(cacheKeyPath) &&
    await File.ReadAllTextAsync(cacheKeyPath) == cacheKey)
{
    var json = await File.ReadAllTextAsync(cachePath);

    bookEmbeddings = JsonSerializer
        .Deserialize<Dictionary<float, float[]>>(json)
        ?? throw new Exception("Cache invalid.");

    Console.WriteLine("\nEmbeddings incarcate din cache.");
}
else
{
    Console.WriteLine("\nGenerare embeddings...");

    var descriptions = validBooks
        .Select(b => b.Description!)
        .ToArray();

    using var response = await httpClient.PostAsJsonAsync(
        "http://localhost:11434/api/embed",
        new
        {
            model = "bge-m3",
            input = descriptions
        });

    response.EnsureSuccessStatusCode();

    var result = await response.Content
        .ReadFromJsonAsync<EmbeddingResponse>()
        ?? throw new Exception("Embeddings indisponibile.");

    if (result.Embeddings.Length != validBooks.Count)
        throw new Exception("Numar incorect de vectori.");

    bookEmbeddings = new Dictionary<float, float[]>();

    for (int i = 0; i < validBooks.Count; i++)
    {
        bookEmbeddings.Add(
            (float)validBooks[i].BookId,
            result.Embeddings[i]);
    }

    // Validare inainte de salvare
    if (bookEmbeddings.Values.Any(v =>
        v.Length != 1024 ||
        v.Any(x => !float.IsFinite(x)) ||
        v.All(x => x == 0)))
    {
        throw new Exception("Embedding invalid.");
    }

    await File.WriteAllTextAsync(
        cachePath,
        JsonSerializer.Serialize(bookEmbeddings));

    await File.WriteAllTextAsync(cacheKeyPath, cacheKey);

    Console.WriteLine("Embeddings generate si salvate.");
}

// Validare inclusiv pentru vectorii din cache
if (!catalogIds.SetEquals(bookEmbeddings.Keys) ||
    bookEmbeddings.Values.Any(v =>
        v.Length != 1024 ||
        v.Any(x => !float.IsFinite(x)) ||
        v.All(x => x == 0)))
{
    throw new Exception("Embeddings invalide.");
}

Console.WriteLine($"Carti cu embeddings: {bookEmbeddings.Count}");

public class BookRating
{
    [LoadColumn(0)]
    public float UserId { get; set; }

    [LoadColumn(1)]
    public float BookId { get; set; }

    [LoadColumn(2), ColumnName("Label")]
    public float Rating { get; set; }
}

public class BookRatingPrediction
{
    public float Score { get; set; }
}
public class CatalogBook
{
    public int BookId { get; set; }
    public string Title { get; set; } = "";
    public string? Description { get; set; }
}

public class EmbeddingResponse
{
    public float[][] Embeddings { get; set; }
        = Array.Empty<float[]>();
}
