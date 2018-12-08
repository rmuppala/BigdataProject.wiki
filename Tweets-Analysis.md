# Tweets Analysis
## Performing Sentiment Analysis on Live Twitter Stream

## [Link to source code](https://github.com/rmuppala/BigdataProject)

youtube video link: https://www.youtube.com/watch?v=MXLIc_y2fw4&t=8s

Label tweets using Stanford core nlp Build Naïve Bayes model. 

Define pipleline 

```val props = new Properties
    props.setProperty("annotators", "tokenize, ssplit, parse, sentiment")
    val pipeline = new StanfordCoreNLP(props)
```

Find out sentiment score 0 - negative, 1- neutral, 2-positive

```
val annotation = pipeline.process(line)
      import scala.collection.JavaConversions._
      for (sentence <- annotation.get(classOf[CoreAnnotations.SentencesAnnotation])) { //Tree tree = sentence.get(SentimentCoreAnnotations.AnnotatedTree.class);
        val tree = sentence.get(classOf[SentimentCoreAnnotations.SentimentAnnotatedTree])
        val sentiment = RNNCoreAnnotations.getPredictedClass(tree)
```

Build Naïve Bayes model
Broadcast Stop words 

`val stopWordsList = sc.broadcast(StopwordsLoader.loadStopWords(PropertiesLoader.nltkStopWords))`

Pre process tweets data

```
tweetText.toLowerCase()
      .replaceAll("\n", "")
      .replaceAll("rt\\s+", "")
      .replaceAll("\\s+@\\w+", "")
      .replaceAll("@\\w+", "")
      .replaceAll("\\s+#\\w+", "")
      .replaceAll("#\\w+", "")
      .replaceAll("(?:https?|http?)://[\\w/%.-]+", "")
      .replaceAll("(?:https?|http?)://[\\w/%.-]+\\s+", "")
      .replaceAll("(?:https?|http?)//[\\w/%.-]+\\s+", "")
      .replaceAll("(?:https?|http?)//[\\w/%.-]+", "")
      .split("\\W+")
      .filter(_.matches("^[a-zA-Z]+$"))
      .filter(!stopWordsList.contains(_))
```

Create data frame from tweets data, split data 70%, 30% training and testing data, data got sentiment score and tweet text

```
val tweetsDF: DataFrame = loadSentiment140File(sc, PropertiesLoader.sentiment140TrainingFilePath)

    //tweetsDF.show()

    tweetsDF.printSchema()

    val allDistinctData = tweetsDF.randomSplit(Array(.70,.30),13L)
    val trainingDataSet = allDistinctData(0)
    val testingDataSet = allDistinctData(1) ``

    val tw1= trainingDataSet.filter("_c1 is not null")
```
Using training generate LableRDD , get the socre ,tweet from data frames Row  and build Navie Model

```
val tw1= trainingDataSet.filter("_c1 is not null")
    //val labeledRDD = tweetsDF.select("score", "text").rdd.map {
      val labeledRDD = tw1.rdd.map {
      case Row(text: String, score: Int) =>
        println(text)
        //val scoreInt = score.toLong
        val scoreInt = score
        val tweetInWords: Seq[String] = MLlibSentimentAnalyzer.getBarebonesTweetText(text, stopWordsList.value)
        LabeledPoint(scoreInt, MLlibSentimentAnalyzer.transformFeatures(tweetInWords))
    }

     labeledRDD.randomSplit(Array(.70,.30),13L)


   val naiveBayesModel: NaiveBayesModel = NaiveBayes.train(labeledRDD, lambda = 1.0, modelType = "multinomial")
    //naiveBayesModel.save(sc, PropertiesLoader.naiveBayesModelPath) */
```

Load Naïve Bayes model, create LableRdd with Test Naïve Model predict sentiment score

```
val naiveBayesModel : NaiveBayesModel = NaiveBayesModel.load(sc, "data/tweets_sentiment/NBModel")

    val tw2= testingDataSet.filter("_c1 is not null")
    val actualVsPredictionRDD = tw2.rdd.map {
      case Row(tweet: String, score: Int) =>
        val tweetText = replaceNewLines(tweet)
        val tweetInWords: Seq[String] = MLlibSentimentAnalyzer.getBarebonesTweetText(tweetText, stopWordsList.value)
        (score.toDouble,
          naiveBayesModel.predict(MLlibSentimentAnalyzer.transformFeatures(tweetInWords))
          )
    }

```
Create Confusion Matrix and findout accuracy

```
val metrics = new MulticlassMetrics(actualVsPredictionRDD)

    val confusionMatrix = metrics.confusionMatrix
    println("Twitter Model Confusion Matrix= \n",confusionMatrix)
    println( "Twitter Model  Accuracy " + metrics.accuracy )

```
Naïve Bayes results
```
(Twitter Model Confusion Matrix= 
,441.0  116.0  60.0  
0.0    11.0   1.0   
0.0    0.0    9.0   )

Twitter Model  Accuracy 0.7225705329153606
```


------------------------Twitters from Livesteam loading to Cassandra-----------------------

Instantiate a Spark Streaming context with a specified refresh timer. We chose 5 seconds.

`val ssc = new StreamingContext(conf, Seconds(5))`
    
TwitterUtils provides the ability to accept filters, this is done using arguments. In this case, we chose @sprint and @sprintcare. Those arguments are grabbed and separated into two different entities to be used later.

`val filters = args.take(args.length)`

Get a feed from Twitter using TwitterUtils.createStream. It accepts three parameters: the spark streaming context, the credentials, and the filters. The filters function to limit the tweets returned by looking for those keywords in the tweet text. In this implementation, the credentials are set up using a twitter4j.properties file, so None is passed to the createStream method.

`val stream = TwitterUtils.createStream(ssc, None, filters)`

The twitter stream is composed of RDDs which can be processed as "status"s. Each individual status can then have the tweet text analyzed for sentiment. We use the CluLab scala wrapper of the StanfordCoreNLP library for sentiment analysis. This returns an array of scores, one score per sentence identified. To get an overall score, these scores are averaged.
```scala
val data = stream.map{status =>

      val sentiment = CoreNLPSentimentAnalyzer.sentiment(status.getText)
      val avgSent = sentiment.reduce(_+_)/sentiment.length
```

We then also attempted to run a Naive Bayes analysis on the live data, but it created several issues: multiple threads were querying twitter for data at once, this resulted in the Twitter API cutting off access to the application; in addition, all these processes consumed all the available system memory resulting in a crash if the program was allowed to run despite all the error notifications from Twitter. Anticipating these results, the database was created with an extra column, and a placeholder 2 was used to map out a new RDD. The information extracted from the tweets was the ID, the geoLocation (if provided, null if not), the language, the user defined location, and the tweet text.
```scala
      val bayesScore = 2

      (status.getId, avgSent, bayesScore, status.getGeoLocation, status.getLang, status.getUser.getLocation, status.getText)
```
This information is then stored to a locally running instance of Cassandra.

To do this, a connection to Cassandra needs to be made in the Spark configuration.
```scala
val conf = new SparkConf()
      .set("cassandra.connection.host","127.0.0.1:9042")
      .setMaster("local[2]")
```

Saving data to Cassandra is straightforward. Since the tweet data is already in the form of an RDD, each RDD can be saved directly to Cassandra by iterating through the processed tweets.
```scala
data.foreachRDD{rdd=>
      if (rdd.count() > 0) {
        rdd.saveToCassandra("tweets","tweet")
      }
    }
```
## Setting up the Cassandra Database
Assuming that Cassandra is already installed and able to run on the host system, the keyspace and table name need to be started in order to save data to Cassandra.

### Create the Keyspace
Since we're dealing with tweet data, the keyspace was set to "tweets".
```
CREATE KEYSPACE "tweets"
WITH replication = {'class': 'SimpleStrategy', 'replication_factor' : 1};
```
### Create the Table
```
USE tweets;
CREATE TABLE tweet(
t_id bigint,
t_avgsent int,
t_bayes int,
t_geo text,
t_lang text,
t_location text,
t_text text.
PRIMARY KEY (t_id));
```
### Set an Index to allow text searching
```sql
CREATE CUSTOM INDEX idx_loc ON tweets.tweet (t_location)
USING 'org.apache.cassandra.index.sasi.SASIIndex'
WITH OPTIONS = {
'mode': 'CONTAINS',
'analyzer_class': 'org.apache.cassandra.index.sasi.analyzer.NonTokenizingAnalyzer',
'case_sensitive': 'false'
};
```
### Querying the data

`SELECT count(*) FROM tweet;`
```
 count
-------
  2304
```
```SQL
SELECT count(*) FROM tweet where t_avgsent = 3 ALLOW FILTERING;
SELECT count(*) FROM tweet where t_avgsent = 2 ALLOW FILTERING;
SELECT count(*) FROM tweet where t_avgsent = 1 ALLOW FILTERING;
```
```
  count(3) count(2)  count(1)
----------------------------
   159      886       1252
```
```SQL
select t_text from tweet where t_text like '%sweepstakes%';
```
```
t_text
-------------------------------------------------------------------------------------------------------------------------------------------------
                                                              My Family = Merry and Bright for the holidays. #MerryandBrightSweepstakes  @sprint
                                                                                        @sprint Trying to save money! #MerryandBrightSweepstakes
                                                                                      @Sprint #MerryandBrightSweepstakes https://t.co/GV3yvgF5z0
                                                                 @sprint #MerryandBrightSweepstakes Spending time with my dad in the hospital ≡ƒÆò
                                                                       @sprint #MerryandBrightSweepstakes hapyt to try and win this Sweepstakes.
                                                                               Love the joy of the holidays! @sprint  #MerryandBrightSweepstakes
                                                                                @sprint Driving 3 hours to see family #MerryandBrightSweepstakes
                                                           @sprint going to s Christmas work party for the first time #MerryandBrightSweepstakes
                                                                                                             @sprint  #MerryandBrightSweepstakes
```
```SQL
select t_text from tweet where t_avgsent = 3 ALLOW FILTERING;
```
```
 t_text
------------------------------------------------------------------------------------------------------------------------------------------------
                                                                                                     @sprint great company!
                                                                                                              @sprintcare @MichelCombes Thanks!
                                                                                                                               @sprint the best
                                                         @sprint I hope everyone has a safe and wonderful holiday! Γ¥ñ∩╕Å #MerryandBrightSweepstakes
    RT @RANGlobal: A great first panel discussion moderated by @MobileExperts1, with @sprint @Bell @ATT talking on the expectations of 5G fromΓÇª
                                                                                       @Sprint #MerryandBrightSweepstakes I am merry and bright
                                                                                                                         @sprint happy holidays
                                                                                                                    @sprint  Best phone company
   RT @icomglobal: See video of @AmpleroInc & @sprint #ArtificialIntelligence Category #Winners in #icom18 #DataCreativity Awards with #ecosysΓÇª
                                                                                       @Sprint #MerryandBrightSweepstakes I am merry and bright

```

## K-Means clustering:

 unsupervised learning algorithm that is mainly used for the clustering and one of the popular method. Basically we need to provide the value of k. based on the value of K the data points are assigned to the clusters with the minimum euclidean distance. 

this is the basic clustering output for the three value of K having 3.


![](https://github.com/Githubhari9966/Bigdata-Programming/blob/master/project/wiki%201.PNG)

after providing the data given to the K-Means algorithm it will throw the graph as:


![](https://github.com/Githubhari9966/Bigdata-Programming/blob/master/project/wiki%202.PNG)

it will give the output  as the count of the tweets as positive, neutral, negative count.


![](https://github.com/Githubhari9966/Bigdata-Programming/blob/master/project/Screen%20Shot%202018-12-07%20at%2012.10.30%20PM.png)


