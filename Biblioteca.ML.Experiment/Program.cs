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
const string embeddingModel = "embeddinggemma";
const int embeddingDimension = 768;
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
    model = embeddingModel,
    dimension = embeddingDimension,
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
            model = embeddingModel,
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
        v.Length != embeddingDimension ||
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
        v.Length != embeddingDimension ||
        v.Any(x => !float.IsFinite(x)) ||
        v.All(x => x == 0)))
{
    throw new Exception("Embeddings invalide.");
}


// C2 - User Profiling

var likedBooksByUser = trainRatings
    .Where(r => r.Rating >= relevanceThreshold)
    .Where(r => bookEmbeddings.ContainsKey(r.BookId))
    .GroupBy(r => r.UserId)
    .ToDictionary(
        g => g.Key,
        g => g.Select(r => r.BookId).ToList()
    );

Console.WriteLine("\n=== C2 - USER PROFILING ===");

Console.WriteLine(
    $"Cititori cu preferinte pozitive: {likedBooksByUser.Count}");

Console.WriteLine(
    $"Cititori fara preferinte pozitive: " +
    $"{knownUsers.Count - likedBooksByUser.Count}");


// Construirea profilurilor semantice
var userProfiles = new Dictionary<float, float[]>();

foreach (var entry in likedBooksByUser)
{
    var userId = entry.Key;
    var likedBookIds = entry.Value;

    var profile = new float[embeddingDimension];

    foreach (var bookId in likedBookIds)
    {
        var embedding = bookEmbeddings[bookId];

        for (int d = 0; d < embeddingDimension; d++)
        {
            profile[d] += embedding[d];
        }
    }

    for (int d = 0; d < embeddingDimension; d++)
    {
        profile[d] /= likedBookIds.Count;
    }

    userProfiles.Add(userId, profile);
}

// Fallback - popularitate carti
var popularityScores = trainRatings
    .Where(r => r.Rating >= relevanceThreshold)
    .GroupBy(r => r.BookId)
    .ToDictionary(
        g => g.Key,
        g => g.Count()
    );

Console.WriteLine($"Profiluri generate: {userProfiles.Count}");

// C2 - Evaluare Precision@K
var precisionsC2 = new List<double>();
int fallbackCount = 0;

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

    // Cartile candidate
    var candidates = allBookIds
        .Where(id => !seenBooks.Contains(id))
        .ToList();

    // Conditii de eligibilitate 
    if (!knownUsers.Contains(userId) ||
        relevantBooks.Count == 0 ||
        candidates.Count < k)
        continue;

    // Verificarea profilului semantic
    bool hasProfile =
        userProfiles.TryGetValue(userId, out var profile)
        && profile.Any(x => x != 0);

    if (!hasProfile)
        fallbackCount++;

    // Generarea recomandarilor
    var recommendations = candidates
        .Select(bookId => new
        {
            BookId = bookId,

            Score = hasProfile
                ? CosineSimilarity(
                    profile!,
                    bookEmbeddings[bookId])
                : popularityScores.GetValueOrDefault(bookId, 0)
        })
        .OrderByDescending(r => r.Score)
        .ThenBy(r => r.BookId)
        .Take(k)
        .ToList();

    // Calcularea preciziei
    int hits = recommendations.Count(r =>
        relevantBooks.Contains(r.BookId));

    double precision = (double)hits / k;

    precisionsC2.Add(precision);
}

double precisionC2 = precisionsC2.Average();

Console.WriteLine("\n=== C2 - PRECISION ===");
Console.WriteLine($"Cititori evaluati: {precisionsC2.Count}");
Console.WriteLine($"Cititori cu fallback: {fallbackCount}");
Console.WriteLine($"Precision@{k}: {precisionC2:P2}");


// Cosine Similarity function
static double CosineSimilarity(float[] a, float[] b)
{
    if (a.Length != b.Length)
        throw new ArgumentException("Dimensiuni diferite.");

    double dotProduct = 0;
    double normA = 0;
    double normB = 0;

    for (int i = 0; i < a.Length; i++)
    {
        dotProduct += (double)a[i] * b[i];
        normA += (double)a[i] * a[i];
        normB += (double)b[i] * b[i];
    }

    if (normA == 0 || normB == 0)
        throw new ArgumentException("Vector cu norma zero.");

    return dotProduct /
        (Math.Sqrt(normA) * Math.Sqrt(normB));
}

Console.WriteLine("\n=== COSINE SIMILARITY TEST ===");

float[] vectorA = { 1f, 0f };
float[] vectorB = { 1f, 0f };
float[] vectorC = { 0f, 1f };
float[] vectorD = { -1f, 0f };

Console.WriteLine(
    $"Identici: {CosineSimilarity(vectorA, vectorB):0.00}");

Console.WriteLine(
    $"Perpendiculari: {CosineSimilarity(vectorA, vectorC):0.00}");

Console.WriteLine(
    $"Opusi: {CosineSimilarity(vectorA, vectorD):0.00}");

//Min-Max function (normalizare scoruri)
static double MinMaxNormalize(
    double value, double min, double max)
{
    if (max == min)
        return 0.5;

    return (value - min) / (max - min);
}

Console.WriteLine("\n=== MIN-MAX NORMALIZATION TEST ===");

Console.WriteLine(
    $"Minim: {MinMaxNormalize(2.0, 2.0, 5.0):0.00}");

Console.WriteLine(
    $"Maxim: {MinMaxNormalize(5.0, 2.0, 5.0):0.00}");

Console.WriteLine(
    $"Mijloc: {MinMaxNormalize(3.5, 2.0, 5.0):0.00}");

Console.WriteLine(
    $"Valori constante: {MinMaxNormalize(3.5, 3.5, 3.5):0.00}");


// C3 - Hybrid Recommender
const double alpha = 0.5;

var precisionsC3 = new List<double>();

foreach (var userGroup in testRatings.GroupBy(r => r.UserId))
{
    var userId = userGroup.Key;

    // Cartile deja evaluate
    var seenBooks = trainRatings
        .Where(r => r.UserId == userId)
        .Select(r => r.BookId)
        .ToHashSet();

    // Cartile relevante din test
    var relevantBooks = userGroup
        .Where(r => r.Rating >= relevanceThreshold)
        .Select(r => r.BookId)
        .ToHashSet();

    // Cartile candidate
    var candidates = allBookIds
        .Where(id => !seenBooks.Contains(id))
        .ToList();

    // Conditiile de eligibilitate
    if (!knownUsers.Contains(userId) ||
        relevantBooks.Count == 0 ||
        candidates.Count < k)
        continue;

    // Verificarea profilului semantic
    bool hasProfile =
        userProfiles.TryGetValue(userId, out var profile)
        && profile.Any(x => x != 0);

    // Calcularea scorurilor C1 si C2
    var scores = candidates
        .Select(bookId => new
        {
            BookId = bookId,

            ScoreC1 = engine.Predict(new BookRating
            {
                UserId = userId,
                BookId = bookId
            }).Score,

            ScoreC2 = hasProfile
                ? CosineSimilarity(
                    profile!,
                    bookEmbeddings[bookId])
                : popularityScores.GetValueOrDefault(bookId, 0)
        })
        .ToList();

    // Minimul si maximul pentru fiecare metoda
    double minC1 = scores.Min(s => s.ScoreC1);
    double maxC1 = scores.Max(s => s.ScoreC1);

    double minC2 = scores.Min(s => s.ScoreC2);
    double maxC2 = scores.Max(s => s.ScoreC2);

    // Normalizarea si combinarea scorurilor
    var recommendations = scores
        .Select(s => new
        {
            s.BookId,

            Score = alpha *
                MinMaxNormalize(s.ScoreC1, minC1, maxC1)
                + (1 - alpha) *
                MinMaxNormalize(s.ScoreC2, minC2, maxC2)
        })
        .OrderByDescending(r => r.Score)
        .ThenBy(r => r.BookId)
        .Take(k)
        .ToList();

    // Calcularea preciziei
    int hits = recommendations.Count(r =>
        relevantBooks.Contains(r.BookId));

    double precision = (double)hits / k;

    precisionsC3.Add(precision);
}

double precisionC3 = precisionsC3.Average();

Console.WriteLine("\n=== C3 - HYBRID RECOMMENDER ===");
Console.WriteLine($"Pondere C1: {alpha:P0}");
Console.WriteLine($"Pondere C2: {1 - alpha:P0}");
Console.WriteLine($"Cititori evaluati: {precisionsC3.Count}");
Console.WriteLine($"Precision@{k}: {precisionC3:P2}");


Console.WriteLine("\n=== FINAL COMPARISON ===");
Console.WriteLine(
    $"C1 - Matrix Factorization: {precisionC1:P2}");
Console.WriteLine(
    $"C2 - Content-Based: {precisionC2:P2}");
Console.WriteLine(
    $"C3 - Hybrid Recommender: {precisionC3:P2}");
Console.WriteLine(
    $"Diferenta C3 - C1: " +
    $"{(precisionC3 - precisionC1) * 100:0.00} pp");
Console.WriteLine(
    $"Diferenta C3 - C2: " +
    $"{(precisionC3 - precisionC2) * 100:0.00} pp");


Console.WriteLine("\nApasa Enter pentru a inchide consola...");
Console.ReadLine();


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
